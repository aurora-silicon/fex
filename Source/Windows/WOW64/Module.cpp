// SPDX-License-Identifier: MIT
/*
$info$
tags: Bin|WOW64
desc: Implements the WOW64 BT module API using FEXCore
$end_info$
*/

// Thanks to André Zwing, whose ideas from https://github.com/AndreRH/hangover this code is based upon

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/DiskCacheFileMapper.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/Utils/EnumOperators.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/FPState.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include "Windows/Common/Allocator.h"
#include "Windows/Common/EnvironmentVariablesHandling.h"
#include "Windows/Common/FEXUnixLib.h"
#include "Windows/Common/MemoryNotifyLock.h"
#include "Windows/Common/SuspendAllThreads.h"
#include "Common/CallRetStack.h"
#include "Common/JITGuardPage.h"
#include "Common/Config.h"
#include "Common/Exception.h"
#include "Common/Wow64ExceptionDispatch.h"
#include "Common/TSOHandlerConfig.h"
#include "Common/ImageTracker.h"
#include "Common/InvalidationTracker.h"
#include "Common/Threads.h"
#include "Common/OvercommitTracker.h"
#include "Common/CPUFeatures.h"
#include "Common/Logging.h"
#include "Common/Module.h"
#include "Common/CRT/CRT.h"
#include "Common/PortabilityInfo.h"
#include "Common/Handle.h"
#include "DummyHandlers.h"
#include "BTInterface.h"
#include "Windows/Common/SHMStats.h"

#include <cstdint>
#include <type_traits>
#include <atomic>
#include <mutex>
#include <utility>
#include <unordered_map>
#include <ntstatus.h>
#include <windef.h>
#include <winternl.h>
#include <wine/debug.h>
#include <wine/unixlib.h>

struct TLS {
  enum class Slot : size_t {
    ENTRY_CONTEXT = WOW64_TLS_MAX_NUMBER - 1,
    CONTROL_WORD = WOW64_TLS_MAX_NUMBER - 2,
    THREAD_STATE = WOW64_TLS_MAX_NUMBER - 3,
    CACHED_CALLRET_SP = WOW64_TLS_MAX_NUMBER - 4,
  };

  _TEB* TEB;

  explicit TLS(_TEB* TEB)
    : TEB(TEB) {}

  WOW64INFO& Wow64Info() const {
    return *reinterpret_cast<WOW64INFO*>(TEB->TlsSlots[WOW64_TLS_WOW64INFO]);
  }

  std::atomic<uint32_t>& ControlWord() const {
    // TODO: Change this when libc++ gains std::atomic_ref support
    return reinterpret_cast<std::atomic<uint32_t>&>(TEB->TlsSlots[FEXCore::ToUnderlying(Slot::CONTROL_WORD)]);
  }

  uint32_t* ControlWordAddress() const {
    return reinterpret_cast<uint32_t*>(&TEB->TlsSlots[FEXCore::ToUnderlying(Slot::CONTROL_WORD)]);
  }

  CONTEXT*& EntryContext() const {
    return reinterpret_cast<CONTEXT*&>(TEB->TlsSlots[FEXCore::ToUnderlying(Slot::ENTRY_CONTEXT)]);
  }

  FEXCore::Core::InternalThreadState*& ThreadState() const {
    return reinterpret_cast<FEXCore::Core::InternalThreadState*&>(TEB->TlsSlots[FEXCore::ToUnderlying(Slot::THREAD_STATE)]);
  }

  // This is used to work around user callback handling (see Wow64KiUserCallbackDispatcher in wine) unbalancing the
  // call-ret stace since user callbacks are returned from using a syscall that we can't really intercept.
  uint64_t& CachedCallRetSp() const {
    return reinterpret_cast<uint64_t&>(TEB->TlsSlots[FEXCore::ToUnderlying(Slot::CACHED_CALLRET_SP)]);
  }

  CHPE_V2_CPU_AREA_INFO*& CpuArea() const {
    return reinterpret_cast<__TEB*>(TEB)->ChpeV2CpuAreaInfo;
  }
};

namespace Context {
[[noreturn]] void SynchronousExceptionHandler(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame);
} // namespace Context

namespace {
uint64_t GetWowTEB(void* TEB) {
  static constexpr size_t WowTEBOffsetMemberOffset {0x180c};
  return static_cast<uint64_t>(
    *reinterpret_cast<LONG*>(reinterpret_cast<uintptr_t>(TEB) + WowTEBOffsetMemberOffset) + reinterpret_cast<uint64_t>(TEB));
}
} // namespace

struct FrontendThreadData {
  FEX::Windows::ScopedHandle ThreadHandle;
  bool InLockedRWXRead {};
  CHPE_V2_CPU_AREA_INFO CpuArea {};
  uint32_t SyscallCallbackDepth {};
  // Passed from the BTCpuNotifyMemoryAlloc / BTCpuNotifyMemoryProtect / BTCpuNotifyUnmapViewOfSection before-hooks to their after-hooks.
  FEX::Windows::MemoryNotifyLock<std::mutex>::Mode AllocNotifyMode {};
  FEX::Windows::MemoryNotifyLock<std::mutex>::Mode ProtectNotifyMode {};
  FEX::Windows::MemoryNotifyLock<std::mutex>::Mode UnmapNotifyMode {};
  FEX::Windows::Wow64ThreadContextCache ContextCache {};

  FrontendThreadData(const TLS& TLS, FEX::Windows::ScopedHandle&& ThreadHandle)
    : ThreadHandle {std::move(ThreadHandle)} {
    auto* Thread = TLS.ThreadState();
    CpuArea.SuspendDoorbell = reinterpret_cast<ULONG*>(&Thread->CurrentFrame->SuspendDoorbell);
    TLS.CpuArea() = &CpuArea;

    WOW64_CONTEXT* WowContext {};
    RtlWow64GetCurrentCpuArea(nullptr, reinterpret_cast<void**>(&WowContext), nullptr);
    ContextCache.WowContext = WowContext;
    ContextCache.WowTEB = GetWowTEB(TLS.TEB);
    if (WowContext) {
      ContextCache.DefaultSs32 = static_cast<uint16_t>(WowContext->SegSs);
    }

    Thread->CurrentFrame->Pointers.SynchronousExceptionHandler = reinterpret_cast<uintptr_t>(&Context::SynchronousExceptionHandler);
  }
};

[[gnu::noinline]] WOW64_CONTEXT* GetWow64ContextSlow() {
  WOW64_CONTEXT* WowContext {};
  RtlWow64GetCurrentCpuArea(nullptr, reinterpret_cast<void**>(&WowContext), nullptr);
  return WowContext;
}

WOW64_CONTEXT* GetWow64Context(FEXCore::Core::InternalThreadState* Thread = nullptr) {
  if (!Thread) {
    Thread = TLS {NtCurrentTeb()}.ThreadState();
  }
  if (Thread && Thread->FrontendPtr) [[likely]] {
    if (auto* Cached = static_cast<WOW64_CONTEXT*>(static_cast<FrontendThreadData*>(Thread->FrontendPtr)->ContextCache.WowContext)) [[likely]] {
      return Cached;
    }
  }
  return GetWow64ContextSlow();
}

class WowSyscallHandler;

namespace {
namespace BridgeInstrs {
  // These directly jumped to by the guest to make system calls
  void* Syscall {};
  void* UnixCall {};
} // namespace BridgeInstrs

fextl::unique_ptr<FEXCore::Context::Context> CTX;
fextl::unique_ptr<FEX::DummyHandlers::DummySignalDelegator> SignalDelegator;
fextl::unique_ptr<WowSyscallHandler> SyscallHandler;
fextl::unique_ptr<FEX::Windows::StatAlloc> StatAllocHandler;

std::optional<FEX::Windows::InvalidationTracker> InvalidationTracker;
std::optional<FEX::Windows::CPUFeatures> CPUFeatures;
std::optional<FEX::Windows::OvercommitTracker> OvercommitTracker;
std::optional<FEX::Windows::ImageTracker> ImageTracker;

std::mutex ThreadCreationMutex;
// Map of TIDs to their FEX thread state, `ThreadCreationMutex` must be locked when accessing
std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*> Threads;
// Orders the memory notifications, see MemoryNotifyLock.h. Taken before ThreadCreationMutex.
FEX::Windows::MemoryNotifyLock<std::mutex> MemoryNotify {ThreadCreationMutex};

decltype(__wine_unix_call_dispatcher) WineUnixCall;
bool IsWineProcess {};
uint32_t KiUserExceptionDispatcher32 {};

std::pair<NTSTATUS, TLS> GetThreadTLS(HANDLE Thread) {
  THREAD_BASIC_INFORMATION Info;
  const NTSTATUS Err = NtQueryInformationThread(Thread, ThreadBasicInformation, &Info, sizeof(Info), nullptr);
  return {Err, TLS {reinterpret_cast<_TEB*>(Info.TebBaseAddress)}};
}

TLS GetTLS() {
  return TLS {NtCurrentTeb()};
}

FrontendThreadData* GetFrontendThreadData(FEXCore::Core::InternalThreadState* Thread) {
  return static_cast<FrontendThreadData*>(Thread->FrontendPtr);
}

FrontendThreadData* GetCurrentFrontendThreadData() {
  auto* Thread = GetTLS().ThreadState();
  return Thread ? GetFrontendThreadData(Thread) : nullptr;
}

void EnterSyscallCallback(FrontendThreadData* FrontendData) {
  if (!FrontendData) {
    return;
  }
  if (FrontendData->SyscallCallbackDepth++ == 0) {
    FrontendData->CpuArea.InSyscallCallback = 1;
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

void LeaveSyscallCallback(FrontendThreadData* FrontendData, bool YieldIfSuspended = true) {
  if (!FrontendData || FrontendData->SyscallCallbackDepth == 0) {
    return;
  }
  if (--FrontendData->SyscallCallbackDepth == 0) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    auto& CpuArea = FrontendData->CpuArea;
    CpuArea.InSyscallCallback = 0;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (YieldIfSuspended && !CpuArea.InSimulation && CpuArea.SuspendDoorbell && __atomic_load_n(CpuArea.SuspendDoorbell, __ATOMIC_ACQUIRE)) {
      CONTEXT ResumeContext;
      RtlCaptureContext(&ResumeContext);
      if (__atomic_load_n(CpuArea.SuspendDoorbell, __ATOMIC_ACQUIRE)) {
        NtContinue(&ResumeContext, FALSE);
      }
    }
  }
}

class ScopedSyscallCallback {
public:
  explicit ScopedSyscallCallback(FrontendThreadData* FrontendData, bool YieldIfSuspended = true)
    : FrontendData {FrontendData}
    , YieldIfSuspended {YieldIfSuspended} {
    EnterSyscallCallback(FrontendData);
  }

  ~ScopedSyscallCallback() {
    LeaveSyscallCallback(FrontendData, YieldIfSuspended);
  }

  ScopedSyscallCallback(const ScopedSyscallCallback&) = delete;
  ScopedSyscallCallback& operator=(const ScopedSyscallCallback&) = delete;

private:
  FrontendThreadData* FrontendData;
  bool YieldIfSuspended;
};

void InvalidateMemoryWriteRange(const void* Address, SIZE_T Size) {
  if (!InvalidationTracker) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  ScopedSyscallCallback CallbackGuard(GetCurrentFrontendThreadData());
  if (Addr && !InvalidationTracker->IntersectsExecutable(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  InvalidationTracker->InvalidateDataWriteInterval(Addr, Len);
}

bool IsDispatcherAddress(uint64_t Address) {
  const auto& Config = SignalDelegator->GetConfig();
  return Address >= Config.DispatcherBegin && Address < Config.DispatcherEnd;
}

void HandleImageMap(uint64_t Address, bool MainImage = false) {
  fextl::string ModulePath = FEX::Windows::GetSectionFilePath(Address);
  fextl::string ModuleName = fextl::string {FEX::Windows::BaseName(ModulePath)};
  InvalidationTracker->HandleImageMap(ModuleName, Address);
  ImageTracker->HandleImageMap(ModulePath, Address, MainImage);
}

void HandleImageUnmap(uint64_t Address, uint64_t Size) {
  ImageTracker->HandleImageUnmap(Address, Size);
}
} // namespace

namespace Context {
void LoadStateFromWowContext(FEXCore::Core::InternalThreadState* Thread) {
  auto& State = Thread->CurrentFrame->State;
  auto* FrontendData = GetFrontendThreadData(Thread);
  WOW64_CONTEXT* Context = GetWow64Context(Thread);

  // General register state

  State.gregs[FEXCore::X86State::REG_RAX] = Context->Eax;
  State.gregs[FEXCore::X86State::REG_RBX] = Context->Ebx;
  State.gregs[FEXCore::X86State::REG_RCX] = Context->Ecx;
  State.gregs[FEXCore::X86State::REG_RDX] = Context->Edx;
  State.gregs[FEXCore::X86State::REG_RSI] = Context->Esi;
  State.gregs[FEXCore::X86State::REG_RDI] = Context->Edi;
  State.gregs[FEXCore::X86State::REG_RBP] = Context->Ebp;
  State.gregs[FEXCore::X86State::REG_RSP] = Context->Esp;

  State.rip = Context->Eip;
  CTX->SetFlagsFromCompactedEFLAGS(Thread, Context->EFlags);

  const uint16_t SegFs = static_cast<uint16_t>(Context->SegFs);
  const uint16_t SegSs = static_cast<uint16_t>(Context->SegSs);
  State.es_idx = Context->SegEs & 0xffff;
  State.cs_idx = Context->SegCs & 0xffff;
  State.ss_idx = SegSs;
  State.ds_idx = Context->SegDs & 0xffff;
  State.fs_idx = SegFs;
  State.gs_idx = Context->SegGs & 0xffff;

  // The TEB is the only populated GDT entry by default. Cache the thread's WowTEB pointer and FS
  // selector so syscall/unixcall re-entries skip redundant GDT repacking when unchanged.
  if (FrontendData) {
    auto& Cache = FrontendData->ContextCache;
    if (Cache.DefaultSs32 == 0 && SegSs != 0) {
      Cache.DefaultSs32 = SegSs;
    }
    if (Cache.ShouldRebuildFsGdt(SegFs, State.fs_cached)) {
      if (Cache.WowTEB == 0) {
        Cache.WowTEB = GetWowTEB(NtCurrentTeb());
      }
      auto GDT = State.GetSegmentFromIndex(State, SegFs);
      State.SetGDTBase(GDT, Cache.WowTEB);
      State.SetGDTLimit(GDT, 0xF'FFFFU);
      State.fs_cached = Cache.WowTEB;
      Cache.RecordFsGdt(SegFs);
    }
  } else {
    auto GDT = State.GetSegmentFromIndex(State, SegFs);
    uint64_t WowTEB = GetWowTEB(NtCurrentTeb());
    State.SetGDTBase(GDT, WowTEB);
    State.SetGDTLimit(GDT, 0xF'FFFFU);
    State.fs_cached = WowTEB;
  }
  State.es_cached = 0;
  State.cs_cached = 0;
  State.ss_cached = 0;
  State.ds_cached = 0;

  // Floating-point register state
  const auto* XSave = reinterpret_cast<XSAVE_FORMAT*>(Context->ExtendedRegisters);

  CTX->SetXMMRegistersFromState(Thread, reinterpret_cast<const __uint128_t*>(XSave->XmmRegisters), nullptr);
  memcpy(State.mm, XSave->FloatRegisters, sizeof(State.mm));

  State.FCW = XSave->ControlWord;
  const uint16_t StatusWord = XSave->StatusWord;
  State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = StatusWord & 1;
  State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (StatusWord >> 8) & 1;
  State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = (StatusWord >> 9) & 1;
  State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = (StatusWord >> 10) & 1;
  State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (StatusWord >> 14) & 1;
  State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = (StatusWord >> 11) & 0b111;
  State.AbridgedFTW = XSave->TagWord;

  // If any debug register state changed, invalidate instruction breakpoints and update state.
  // Fast-path: collapse all 6 comparisons into one OR-chain (common case on every syscall: all zero/unchanged).
  const uint64_t Dr7Diff = static_cast<uint64_t>(Context->Dr7) ^ State.Dr7;
  const uint64_t DrDiff = (static_cast<uint64_t>(Context->Dr0) ^ State.Dr[0]) | (static_cast<uint64_t>(Context->Dr1) ^ State.Dr[1]) |
                          (static_cast<uint64_t>(Context->Dr2) ^ State.Dr[2]) | (static_cast<uint64_t>(Context->Dr3) ^ State.Dr[3]) |
                          (static_cast<uint64_t>(Context->Dr6) ^ State.Dr6) | Dr7Diff;
  if (DrDiff != 0) [[unlikely]] {
    const bool Dr0Changed = (Context->Dr0 != State.Dr[0]) || (Dr7Diff & ((0b1111ULL << 16) | (0b11ULL << 0)));
    const bool Dr1Changed = (Context->Dr1 != State.Dr[1]) || (Dr7Diff & ((0b1111ULL << 20) | (0b11ULL << 2)));
    const bool Dr2Changed = (Context->Dr2 != State.Dr[2]) || (Dr7Diff & ((0b1111ULL << 24) | (0b11ULL << 4)));
    const bool Dr3Changed = (Context->Dr3 != State.Dr[3]) || (Dr7Diff & ((0b1111ULL << 28) | (0b11ULL << 6)));

    if (Dr0Changed || Dr1Changed || Dr2Changed || Dr3Changed) {
      std::scoped_lock Lock(ThreadCreationMutex);
      // Need to clear both context and state addresses if changed.
      // Only if the BP type was instruction class.
      if (Dr0Changed) {
        if (Context->Dr0 && ((Context->Dr7 >> 16) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(Context->Dr0, 8, false);
        }

        if (State.Dr[0] && ((State.Dr7 >> 16) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(State.Dr[0], 8, false);
        }
      }
      if (Dr1Changed) {
        if (Context->Dr1 && ((Context->Dr7 >> 20) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(Context->Dr1, 8, false);
        }

        if (State.Dr[1] && ((State.Dr7 >> 20) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(State.Dr[1], 8, false);
        }
      }
      if (Dr2Changed) {
        if (Context->Dr2 && ((Context->Dr7 >> 24) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(Context->Dr2, 8, false);
        }

        if (State.Dr[2] && ((State.Dr7 >> 24) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(State.Dr[2], 8, false);
        }
      }
      if (Dr3Changed) {
        if (Context->Dr3 && ((Context->Dr7 >> 28) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(Context->Dr3, 8, false);
        }

        if (State.Dr[3] && ((State.Dr7 >> 28) & 0b11) == 0) {
          InvalidationTracker->InvalidateAlignedInterval(State.Dr[3], 8, false);
        }
      }
    }

    State.Dr[0] = Context->Dr0;
    State.Dr[1] = Context->Dr1;
    State.Dr[2] = Context->Dr2;
    State.Dr[3] = Context->Dr3;
    State.Dr6 = Context->Dr6;
    State.Dr7 = Context->Dr7;
  }
}

void StoreWowContextFromState(FEXCore::Core::InternalThreadState* Thread, WOW64_CONTEXT* Context) {
  auto& State = Thread->CurrentFrame->State;

  // General register state

  Context->Eax = State.gregs[FEXCore::X86State::REG_RAX];
  Context->Ebx = State.gregs[FEXCore::X86State::REG_RBX];
  Context->Ecx = State.gregs[FEXCore::X86State::REG_RCX];
  Context->Edx = State.gregs[FEXCore::X86State::REG_RDX];
  Context->Esi = State.gregs[FEXCore::X86State::REG_RSI];
  Context->Edi = State.gregs[FEXCore::X86State::REG_RDI];
  Context->Ebp = State.gregs[FEXCore::X86State::REG_RBP];
  Context->Esp = State.gregs[FEXCore::X86State::REG_RSP];

  Context->Eip = State.rip;
  Context->EFlags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);

  Context->SegEs = State.es_idx;
  Context->SegCs = State.cs_idx;
  Context->SegSs = State.ss_idx;
  Context->SegDs = State.ds_idx;
  Context->SegFs = State.fs_idx;
  Context->SegGs = State.gs_idx;

  // Floating-point register state

  auto* XSave = reinterpret_cast<XSAVE_FORMAT*>(Context->ExtendedRegisters);

  CTX->ReconstructXMMRegisters(Thread, reinterpret_cast<__uint128_t*>(XSave->XmmRegisters), nullptr);
  memcpy(XSave->FloatRegisters, State.mm, sizeof(State.mm));

  XSave->ControlWord = State.FCW;
  XSave->StatusWord = (State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] << 11) | (State.flags[FEXCore::X86State::X87FLAG_C0_LOC] << 8) |
                      (State.flags[FEXCore::X86State::X87FLAG_C1_LOC] << 9) | (State.flags[FEXCore::X86State::X87FLAG_C2_LOC] << 10) |
                      (State.flags[FEXCore::X86State::X87FLAG_C3_LOC] << 14) | State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
  XSave->TagWord = State.AbridgedFTW;

  Context->FloatSave.ControlWord = XSave->ControlWord;
  Context->FloatSave.StatusWord = XSave->StatusWord;
  Context->FloatSave.TagWord = FEXCore::FPState::ConvertFromAbridgedFTW(XSave->StatusWord, State.mm, XSave->TagWord);
  Context->FloatSave.ErrorOffset = XSave->ErrorOffset;
  Context->FloatSave.ErrorSelector = XSave->ErrorSelector | (XSave->ErrorOpcode << 16);
  Context->FloatSave.DataOffset = XSave->DataOffset;
  Context->FloatSave.DataSelector = XSave->DataSelector;
  Context->FloatSave.Cr0NpxState = XSave->StatusWord | 0xffff0000;

  // Save the debug register state to the context.
  Context->Dr0 = State.Dr[0];
  Context->Dr1 = State.Dr[1];
  Context->Dr2 = State.Dr[2];
  Context->Dr3 = State.Dr[3];
  Context->Dr6 = State.Dr6;
  Context->Dr7 = State.Dr7;
}

void FlushThreadStateContext(FEXCore::Core::InternalThreadState* Thread) {
  StoreWowContextFromState(Thread, GetWow64Context(Thread));
}

void ReconstructThreadState(FEXCore::Core::InternalThreadState* Thread, CONTEXT* Context) {
  const auto& Config = SignalDelegator->GetConfig();
  auto& State = Thread->CurrentFrame->State;

  State.rip = CTX->RestoreRIPFromHostPC(Thread, Context->Pc);
  Context->Fpcr = CTX->RestoreFPCRFromHostPC(Thread, Context->Pc, Context->Fpcr);

  // Spill all SRA GPRs
  for (size_t i = 0; i < Config.SRAGPRCount; i++) {
    State.gregs[i] = Context->X[Config.SRAGPRMapping[i]];
  }

  // Spill all SRA FPRs
  for (size_t i = 0; i < Config.SRAFPRCount; i++) {
    memcpy(State.xmm.sse.data[i], &Context->V[Config.SRAFPRMapping[i]], sizeof(__uint128_t));
  }
  CTX->SpillPinnedVectorState(Thread, Context->Pc, reinterpret_cast<const __uint128_t*>(&Context->V[0]));

  // Spill EFlags
  uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, Context->Pc, Context->X, Context->Cpsr);
  CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);
}

WOW64_CONTEXT* ReconstructWowContext(FEXCore::Core::InternalThreadState* Thread, CONTEXT* Context, bool IsDispatcher) {
  if (!IsDispatcher) {
    ReconstructThreadState(Thread, Context);
  }

  WOW64_CONTEXT* WowContext = GetWow64Context(Thread);
  auto* XSave = reinterpret_cast<XSAVE_FORMAT*>(WowContext->ExtendedRegisters);
  XSave->ControlWord = 0x27f;
  XSave->MxCsr = 0x1f80;

  StoreWowContextFromState(Thread, WowContext);
  return WowContext;
}

static std::optional<FEX::Windows::TSOHandlerConfig> HandlerConfig;

bool HandleUnalignedAccess(FEXCore::Core::InternalThreadState* Thread, CONTEXT* Context, bool IsInCodeBuffer) {
  if (!IsInCodeBuffer) {
    return false;
  }

  FEXCore::ArchHelpers::Arm64::EmulatedAtomicState AtomicState;
  const auto Result = FEXCore::ArchHelpers::Arm64::HandleUnalignedAccess(Thread, HandlerConfig->GetUnalignedHandlerType(), Context->Pc,
                                                                         &Context->X0, AtomicState);
  Context->Pc += Result.value_or(0);
  return Result.has_value();
}

void LockJITContext() {
  TLS TLS = GetTLS();
  TLS.CpuArea()->InSimulation = -1;
  LoadStateFromWowContext(TLS.ThreadState());
}

void UnlockJITContext() {
  CHPE_V2_CPU_AREA_INFO* CpuArea = GetTLS().CpuArea();
  CpuArea->InSimulation = 0;
  if (*CpuArea->SuspendDoorbell) {
    CONTEXT ResumeContext;
    RtlCaptureContext(&ResumeContext);
    if (*CpuArea->SuspendDoorbell) {
      NtContinue(&ResumeContext, FALSE);
    }
  }
}

bool HandleSuspendInterrupt(FEXCore::Core::InternalThreadState* Thread, CONTEXT* Context) {
  static constexpr uint32_t SuspendTrapMagic {0xD4395FC0}; // brk #0xCAFE
  if (*reinterpret_cast<uint32_t*>(Context->Pc) != SuspendTrapMagic) {
    return false;
  }

  // Since interrupts only happen at the start of blocks, the reconstructed state should be entirely accurate
  ReconstructThreadState(Thread, Context);
  FlushThreadStateContext(Thread);

  // Yield to the suspender
  UnlockJITContext();
  LockJITContext();

  // Adjust context to return to the dispatcher, reloading SRA from thread state
  const auto& Config = SignalDelegator->GetConfig();
  Context->Pc = Config.AbsoluteLoopTopAddressFillSRA;
  Context->X1 = 0; // Set ENTRY_FILL_SRA_SINGLE_INST_REG
  return true;
}

[[noreturn]]
__attribute__((naked)) static void JumpToDispatcherFillSRA(uintptr_t TargetPC, uintptr_t ReturningSp, void* Frame) {
  asm("mov sp, x1\n"
      "mov x28, x2\n"
      "mov x1, #0\n" // Zero ENTRY_FILL_SRA_SINGLE_INST_REG
      "br x0\n");
}

bool TryDirectDispatchWow64GuestException(FEXCore::Core::InternalThreadState* Thread, WOW64_CONTEXT* WowContext,
                                          const EXCEPTION_RECORD& GuestException, BOOL FirstChance, bool CanonicalDispatcherFrame) {
  using LayoutT = FEX::Windows::WineWow64ExcStackLayout<WOW64_CONTEXT>;
  static_assert(sizeof(WOW64_CONTEXT) == FEX::Windows::Wow64ExcContextSize);
  static_assert(offsetof(LayoutT, Context) == FEX::Windows::Wow64ExcContextOffset);
  static_assert(offsetof(LayoutT, ContextEx) == FEX::Windows::Wow64ExcContextOffset + FEX::Windows::Wow64ExcContextSize);
  static_assert(sizeof(LayoutT) == FEX::Windows::Wow64ExcLayoutSize);

  auto* FrontendData = GetFrontendThreadData(Thread);
  const auto* Teb = reinterpret_cast<const __TEB*>(NtCurrentTeb());
  const uint64_t WowTEB = (FrontendData && FrontendData->ContextCache.WowTEB) ? FrontendData->ContextCache.WowTEB : GetWowTEB(NtCurrentTeb());
  const auto* Tib32 = reinterpret_cast<const NT_TIB32*>(WowTEB);
  const uint16_t DefaultSs32 = FrontendData ? FrontendData->ContextCache.DefaultSs32 : 0;

  const auto Decision = FEX::Windows::CheckDirectDispatchWow64GuestException({
    .FirstChance = FirstChance != FALSE,
    .IsWine = IsWineProcess,
    .BeingDebugged = Teb && Teb->Peb && Teb->Peb->BeingDebugged != 0,
    .HasNestedExceptionRecord = GuestException.ExceptionRecord != nullptr,
    .CanonicalDispatcherFrame = CanonicalDispatcherFrame,
    .KiUserExceptionDispatcher32 = KiUserExceptionDispatcher32,
    .SuspendDoorbell = Thread->CurrentFrame->SuspendDoorbell,
    .ExceptionFlags = GuestException.ExceptionFlags,
    .NumberParameters = GuestException.NumberParameters,
    .SegSs = static_cast<uint16_t>(WowContext->SegSs),
    .DefaultSs32 = DefaultSs32,
    .GuestEsp = WowContext->Esp,
    .StackBase = Tib32 ? Tib32->StackBase : 0,
    .StackLimit = Tib32 ? Tib32->StackLimit : 0,
  });

  if (!Decision.Allowed) {
    return false;
  }

  auto* Layout = reinterpret_cast<LayoutT*>(static_cast<uintptr_t>(Decision.TargetEsp));
  Layout->RecPtr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&Layout->Rec));
  Layout->ContextPtr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&Layout->Context));
  Layout->Rec.ExceptionCode = GuestException.ExceptionCode;
  Layout->Rec.ExceptionFlags = GuestException.ExceptionFlags;
  Layout->Rec.ExceptionRecord = 0;
  Layout->Rec.ExceptionAddress = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(GuestException.ExceptionAddress));
  Layout->Rec.NumberParameters = GuestException.NumberParameters;
  for (uint32_t i = 0; i < GuestException.NumberParameters; ++i) {
    Layout->Rec.ExceptionInformation[i] = static_cast<uint32_t>(GuestException.ExceptionInformation[i]);
  }

  Layout->Context = *WowContext;
  Layout->Context.ContextFlags = FEX::Windows::Wow64ContextAllFlags;
  if (GuestException.ExceptionCode == EXCEPTION_BREAKPOINT) {
    // Match Wine wow64 call_user_exception_dispatcher() breakpoint EIP adjustment under WOW64_CPUFLAGS_SOFTWARE.
    Layout->Context.Eip--;
  }
  FEX::Windows::InitWineWow64EmptyXState(Layout->ContextEx);

  const uint32_t NewEFlags = WowContext->EFlags & FEX::Windows::Wow64GuestExceptionEFlagsMask;
  WowContext->Esp = Decision.TargetEsp;
  WowContext->Eip = KiUserExceptionDispatcher32;
  WowContext->EFlags = NewEFlags;

  auto& State = Thread->CurrentFrame->State;
  State.rip = KiUserExceptionDispatcher32;
  State.gregs[FEXCore::X86State::REG_RSP] = Decision.TargetEsp;
  CTX->SetFlagsFromCompactedEFLAGS(Thread, NewEFlags);
  return true;
}

[[noreturn]] void SynchronousExceptionHandler(FEXCore::Context::Context*, FEXCore::Core::CpuStateFrame* Frame) {
  auto* Thread = Frame->Thread;
  auto& Fault = Frame->SynchronousFaultData;
  const auto& Config = SignalDelegator->GetConfig();

  if (Fault.FaultToTopAndGeneratedException && Fault.Signal == FEXCore::Core::FAULT_SIGSEGV && Fault.TrapNo == FEXCore::X86State::X86_TRAPNO_PF) {
    bool DroppedStale = false;
    {
      std::scoped_lock Lock(ThreadCreationMutex);
      DroppedStale = InvalidationTracker && InvalidationTracker->HandleStaleExecuteFault(Frame);
    }
    if (DroppedStale) {
      LogMan::Msg::DFmt("Dropped an outdated NoExec block: rip: {:X}", Frame->State.rip);
      JumpToDispatcherFillSRA(Config.AbsoluteLoopTopAddressFillSRA, Frame->ReturningStackLocation, Frame);
    }
  }

  WOW64_CONTEXT* WowContext = GetWow64Context(Thread);
  auto* XSave = reinterpret_cast<XSAVE_FORMAT*>(WowContext->ExtendedRegisters);
  XSave->ControlWord = 0x27f;
  XSave->MxCsr = 0x1f80;
  StoreWowContextFromState(Thread, WowContext);

  EXCEPTION_RECORD Record {};
  switch (Fault.Signal) {
  case FEXCore::Core::FAULT_SIGILL: Record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION; break;
  case FEXCore::Core::FAULT_SIGFPE: Record.ExceptionCode = EXCEPTION_INT_DIVIDE_BY_ZERO; break;
  case FEXCore::Core::FAULT_SIGTRAP:
    switch (Fault.TrapNo) {
    case FEXCore::X86State::X86_TRAPNO_DB: Record.ExceptionCode = EXCEPTION_SINGLE_STEP; break;
    case FEXCore::X86State::X86_TRAPNO_BP: Record.ExceptionCode = EXCEPTION_BREAKPOINT; break;
    default: LogMan::Msg::EFmt("Unknown SIGTRAP trap: {}", Fault.TrapNo); break;
    }
    break;
  case FEXCore::Core::FAULT_SIGSEGV: Record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION; break;
  default: Record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION; break;
  }

  BOOL FirstChance = TRUE;
  EXCEPTION_RECORD GuestException =
    FEX::Windows::HandleGuestException(Fault, Record, WowContext->Eip, WowContext->Eax, WowContext->Ecx, FirstChance);
  if (GuestException.ExceptionCode == EXCEPTION_SINGLE_STEP) {
    WowContext->EFlags &= ~(1 << FEXCore::X86State::RFLAG_TF_RAW_LOC);
  }

  if (TryDirectDispatchWow64GuestException(Thread, WowContext, GuestException, FirstChance, true)) {
    JumpToDispatcherFillSRA(Config.AbsoluteLoopTopAddressFillSRA, Frame->ReturningStackLocation, Frame);
  }

  UnlockJITContext();
  NtRaiseException(&GuestException, GetTLS().EntryContext(), FirstChance);
  ERROR_AND_DIE_FMT("SynchronousExceptionHandler: NtRaiseException returned");
}
} // namespace Context

// Calls a 1-argument function `Func` setting the parent unwind frame information to the given SP and PC
__attribute__((naked)) extern "C" uint64_t SEHFrameTrampoline1Args(void* Arg0, void* Func, uint64_t Sp, uint64_t Pc) {
  asm(".seh_proc SEHFrameTrampoline1Args;"
      "stp x2, x3, [sp, #-0x10]!;"
      ".seh_pushframe;"
      "stp x29, x30, [sp, #-0x10]!;"
      ".seh_save_fplr_x 16;"
      ".seh_endprologue;"
      "blr x1;"
      "ldp x29, x30, [sp], 0x20;"
      "ret;"
      ".seh_endproc;");
}

// Calls a 2-argument function `Func` setting the parent unwind frame information to the given SP and PC
__attribute__((naked)) extern "C" uint64_t SEHFrameTrampoline2Args(void* Arg0, void* Arg1, void* Func, uint64_t Sp, uint64_t Pc) {
  asm(".seh_proc SEHFrameTrampoline2Args;"
      "stp x3, x4, [sp, #-0x10]!;"
      ".seh_pushframe;"
      "stp x29, x30, [sp, #-0x10]!;"
      ".seh_save_fplr_x 16;"
      ".seh_endprologue;"
      "blr x2;"
      "ldp x29, x30, [sp], 0x20;"
      "ret;"
      ".seh_endproc;");
}

class WowSyscallHandler : public FEXCore::HLE::SyscallHandler, public FEXCore::Allocator::FEXAllocOperators {
public:
  WowSyscallHandler() = default;

  static void HandleSyscallImpl(FEXCore::Core::CpuStateFrame* Frame) {
    auto* Thread = Frame->Thread;
    const uint64_t ReturnRIP = *(uint32_t*)(Frame->State.gregs[FEXCore::X86State::REG_RSP]); // Return address from the stack
    uint64_t ReturnRSP = Frame->State.gregs[FEXCore::X86State::REG_RSP] + 4;                 // Stack pointer after popping return address
    uint64_t ReturnRAX = 0;

    if (Frame->State.rip == (uint64_t)BridgeInstrs::UnixCall) {
      struct StackLayout {
        unixlib_handle_t Handle;
        UINT32 ID;
        ULONG32 Args;
      }* StackArgs = reinterpret_cast<StackLayout*>(ReturnRSP);

      Frame->State.gregs[FEXCore::X86State::REG_RSP] = ReturnRSP + sizeof(StackLayout);
      Frame->State.rip = ReturnRIP;

      Context::FlushThreadStateContext(Thread);
      Context::UnlockJITContext();
      ReturnRAX = static_cast<uint64_t>(WineUnixCall(StackArgs->Handle, StackArgs->ID, ULongToPtr(StackArgs->Args)));
      Context::LockJITContext();
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = ReturnRAX;
    } else if (Frame->State.rip == (uint64_t)BridgeInstrs::Syscall) {
      const uint64_t EntryRAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];

      Frame->State.gregs[FEXCore::X86State::REG_RSP] = ReturnRSP;
      Frame->State.rip = ReturnRIP;

      Context::FlushThreadStateContext(Thread);
      Context::UnlockJITContext();
      Wow64ProcessPendingCrossProcessItems();
      ReturnRAX = static_cast<uint64_t>(Wow64SystemServiceEx(static_cast<UINT>(EntryRAX), reinterpret_cast<UINT*>(ReturnRSP + 4)));
      Context::LockJITContext();
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = ReturnRAX;
    }
  }

  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    const auto TLS = GetTLS();
    // Stash the the context pointer on the stack, as Simulate can be called from this syscall handler which would overwrite it
    CONTEXT* EntryContext = TLS.EntryContext();
    // Call the syscall handler with unwind information pointing to Simulate as its caller
    SEHFrameTrampoline1Args(reinterpret_cast<void*>(Frame), reinterpret_cast<void*>(&HandleSyscallImpl), EntryContext->Sp, EntryContext->Pc);
    TLS.EntryContext() = EntryContext;
  }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    return ImageTracker->LookupExecutableFileSection(Address);
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override {
    InvalidationTracker->ReprotectRWXIntervals(Start, Length);
  }

  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override {
    std::scoped_lock Lock(ThreadCreationMutex);
    InvalidationTracker->InvalidateAlignedInterval(Start, Length, false);
  }

  void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                uint64_t HostBlockBegin = 0) override {
    if (Thread && HostBlockBegin != 0 && CTX->TryInvalidateInlineSMCBlockLocal(Thread, EntryRIP, FailingRIP, HostBlockBegin)) {
      return;
    }
    std::scoped_lock Lock(ThreadCreationMutex);
    InvalidationTracker->InvalidateBlock(Thread, EntryRIP, FailingRIP, HostBlockBegin);
  }

  void MarkOvercommitRange(uint64_t Start, uint64_t Length) override {
    OvercommitTracker->MarkRange(Start, Length);
  }

  void UnmarkOvercommitRange(uint64_t Start, uint64_t Length) override {
    OvercommitTracker->UnmarkRange(Start, Length);
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) override {
    return InvalidationTracker->QueryExecutableRange(Address);
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress = 0,
                            bool* SameImageSection = nullptr) override {
    return InvalidationTracker->IsRangeReadOnly(Address, Size, CodeAddress, SameImageSection);
  }

  void PreCompile() override {
    Wow64ProcessPendingCrossProcessItems();
  }
};

FEX_DEFINE_WINE_APFLG_CPSR_PROBE(ProbeWineAPFLGCPSR, "NtContinue")

void BTCpuProcessInit() {
  FEX::Windows::InitCRTProcess();
  FEX::Windows::SetupThreadHandlers();
  const auto ExecutablePath = FEX::Windows::GetExecutableFilePath();
  const auto ExecutableName = FEX::Windows::BaseName(ExecutablePath);
  FEX::Config::LoadConfig(fextl::string {ExecutableName}, _environ, FEX::ReadPortabilityInformation());
  FEXCore::Config::ReloadMetaLayer();
  FEX::Windows::Logging::Init();

  FEXCore::Config::Set(FEXCore::Config::CONFIG_INTERPRETER_INSTALLED, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, ExecutablePath);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, ExecutableName);

  FEXCore::Profiler::Init("", "");

  SignalDelegator = fextl::make_unique<FEX::DummyHandlers::DummySignalDelegator>();
  SyscallHandler = fextl::make_unique<WowSyscallHandler>();
  const auto NtDll = GetModuleHandleW(L"ntdll.dll");
  const bool IsWine = !!GetProcAddress(NtDll, "wine_get_version");
  IsWineProcess = IsWine;
  OvercommitTracker.emplace(IsWine);

  FEX::Windows::Allocator::SetupHooks(NtDll);
  FEX::Windows::UnixLib::Init(NtDll);
  if (FEX::Windows::UnixLib::Available()) {
    FEXCore::DiskCache::SetFileMapper(FEX::Windows::UnixLib::MapFile, FEX::Windows::UnixLib::UnmapFile,
                                      FEX::Windows::UnixLib::AdviseRandomAccess);
  }

  bool SupportsAPFLG = false;
  {
    auto HostFeatures = FEX::Windows::CPUFeatures::FetchHostFeatures(IsWine, FEXCore::HostFeatures::HostTypeEnum::Wow64,
                                                                     FEX::Windows::UnixLib::GetPID(), ProbeWineAPFLGCPSR);
    SupportsAPFLG = HostFeatures.SupportsAPFLG;
    HostFeatures.ProcessFeatures.SupportsFaultFreeSynchronousFaults = true;
    FEX_CONFIG_OPT(TSOEnabled, TSOENABLED);
    if (TSOEnabled() && FEX::Windows::UnixLib::TryEnableHardwareTSO()) {
      HostFeatures.SupportsHardwareTSO = true;
    }
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
  }

  CTX->SetSignalDelegator(SignalDelegator.get());
  CTX->SetSyscallHandler(SyscallHandler.get());
  CTX->InitCore();
  Context::HandlerConfig.emplace(*CTX);
  InvalidationTracker.emplace(*CTX, Threads);
  ImageTracker.emplace(*CTX, false);

  auto MainModule = reinterpret_cast<__TEB*>(NtCurrentTeb())->Peb->ImageBaseAddress;
  HandleImageMap(reinterpret_cast<uint64_t>(MainModule), true);

  auto* InitBlock = reinterpret_cast<SYSTEM_DLL_INIT_BLOCK*>(GetProcAddress(NtDll, "LdrSystemDllInitBlock"));
  HandleImageMap(InitBlock->ntdll_handle);
  if (InitBlock->pKiUserExceptionDispatcher <= 0xFFFF'FFFFULL) {
    KiUserExceptionDispatcher32 = static_cast<uint32_t>(InitBlock->pKiUserExceptionDispatcher);
  }

  CPUFeatures.emplace(*CTX, SupportsAPFLG);

  // Allocate the syscall/unixcall trampolines in the lower 2GB of the address space
  SIZE_T Size = 4;
  void* Addr = nullptr;
  NtAllocateVirtualMemory(NtCurrentProcess(), &Addr, (1U << 31) - 1, &Size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
  InvalidationTracker->HandleMemoryProtectionNotification(reinterpret_cast<uint64_t>(Addr), Size, PAGE_EXECUTE);
  *reinterpret_cast<uint32_t*>(Addr) = 0x2ecd2ecd;
  BridgeInstrs::Syscall = Addr;
  BridgeInstrs::UnixCall = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Addr) + 2);

  const auto Sym = GetProcAddress(NtDll, "__wine_unix_call_dispatcher");
  if (Sym) {
    WineUnixCall = *reinterpret_cast<decltype(WineUnixCall)*>(Sym);
  }

  FEX::Windows::SetupEnvironmentVariableValues(NtDll);

  // wow64.dll will only initialise the cross-process queue if this is set
  GetTLS().Wow64Info().CpuFlags = WOW64_CPUFLAGS_SOFTWARE;

  FEX_CONFIG_OPT(ProfileStats, PROFILESTATS);
  FEX_CONFIG_OPT(StartupSleep, STARTUPSLEEP);
  FEX_CONFIG_OPT(StartupSleepProcName, STARTUPSLEEPPROCNAME);

  if (IsWine && ProfileStats()) {
    StatAllocHandler = fextl::make_unique<FEX::Windows::StatAlloc>(FEXCore::SHMStats::AppType::WIN_WOW64);
  }

  if (StartupSleep() && (StartupSleepProcName().empty() || ExecutableName == StartupSleepProcName())) {
    LogMan::Msg::IFmt("[{}][{}] Sleeping for {} seconds", GetCurrentProcessId(), ExecutableName, StartupSleep());
    std::this_thread::sleep_for(std::chrono::seconds(StartupSleep()));
  }
}

static void SuspendAllThreads() {
  FEX::Windows::SuspendAllThreads(
    ThreadCreationMutex, Threads, GetCurrentThreadId(),
    [](FEXCore::Core::InternalThreadState* Thread) -> std::optional<FEX::Windows::ScopedHandle> {
      const auto& ThreadHandle = GetFrontendThreadData(Thread)->ThreadHandle;
      ULONG SuspendCount {};
      RtlWow64SuspendThread(*ThreadHandle, &SuspendCount);
      if (SuspendCount == 0) {
        // Wasn't suspended.
        return std::nullopt;
      }
      // Waited on with the lock released, when the thread may already have freed its FrontendThreadData in BTCpuThreadTerm.
      return FEX::Windows::DupHandle(*ThreadHandle, THREAD_GET_CONTEXT);
    },
    [](const FEX::Windows::ScopedHandle& ThreadHandle) {
      // This will wait for the thread to be suspended. SuspendCount may saturate to max, but we don't care here.
      CONTEXT TmpContext;
      TmpContext.ContextFlags = CONTEXT_CONTROL;
      NtGetContextThread(*ThreadHandle, &TmpContext);
    });
}

void BTCpuProcessTerm(HANDLE Handle, BOOL After, ULONG Status) {
  if (After == false) {
    // Someone called `NtTerminateProcess`. It is FEX's responsibility to spin down the threads in this moment.
    // After we return from this, WINE will start indiscriminately killing threads with SIGQUIT.
    // If we don't stop them now, then locks will be held by dead threads while the final process thread is trying to finish.
    // This isn't 100% correct since another process calling `NtTerminateProcess` on our current process will SIGQUIT without warning.
    // We need WINE patches to capture this properly.
    SuspendAllThreads();
    // The threads of FEXCore aren't in the list above, so they get killed as well.
    CTX->PrepareForProcessEnd();
  }
}

void BTCpuThreadInit() {
  if (CPUFeatures) {
    CPUFeatures->EnableAPFLGForCurrentThread();
  }
  if (CTX && CTX->IsHardwareTSOSupported()) {
    FEX::Windows::UnixLib::TryEnableHardwareTSO();
  }

  static constexpr size_t DefaultWow64CS {4};
  std::scoped_lock Lock(ThreadCreationMutex);
  FEX::Windows::InitCRTThread();
  auto* Thread = CTX->CreateThread();

  // Default segment setup.
  auto Frame = Thread->CurrentFrame;
  auto NewSegments = new FEXCore::Core::CPUState::gdt_segment[32]();

  // Setup initial code-segment GDT
  auto& GDT = NewSegments[DefaultWow64CS];
  FEXCore::Core::CPUState::SetGDTBase(&GDT, 0);
  FEXCore::Core::CPUState::SetGDTLimit(&GDT, 0xF'FFFFU);
  GDT.L = 0; // L = Long Mode = 32-bit
  GDT.D = 1; // D = Default Operand Size = 32-bit

  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &NewSegments[0];
  // TODO: LDTs are currently unsupported, mirror them to GDT.
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &NewSegments[0];

  Frame->State.cs_idx = DefaultWow64CS << 3;
  Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(GDT);

  FEX::Windows::CallRetStack::InitializeThread(Thread);

  const auto TLS = GetTLS();
  TLS.ThreadState() = Thread;

  auto ThreadTID = GetCurrentThreadId();
  Thread->FrontendPtr = new FrontendThreadData(
    TLS, FEX::Windows::DupHandle(GetCurrentThread(), THREAD_QUERY_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT));
  Threads.emplace(ThreadTID, Thread);
  if (StatAllocHandler) {
    Thread->ThreadStats = StatAllocHandler->AllocateSlot(ThreadTID);
  }
}

void BTCpuThreadTerm(HANDLE Thread, LONG ExitCode) {
  if (!FEX::Windows::ValidateHandleAccess(Thread, THREAD_TERMINATE)) {
    return;
  }

  auto ThreadDup = FEX::Windows::DupHandle(Thread, THREAD_QUERY_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT);

  THREAD_BASIC_INFORMATION Info;
  if (auto Err = NtQueryInformationThread(*ThreadDup, ThreadBasicInformation, &Info, sizeof(Info), nullptr); Err) {
    return;
  }

  LogMan::Msg::IFmt("Terminating {}", Info.ClientId.UniqueThread);
  const auto ThreadTID = reinterpret_cast<uint64_t>(Info.ClientId.UniqueThread);
  bool Self = ThreadTID == GetCurrentThreadId();
  if (!Self) {
    CONTEXT TmpContext;
    // If we are suspending a thread that isn't ourselves, try to suspend it first so we know internal JIT locks aren't being held.
    RtlWow64SuspendThread(*ThreadDup, NULL);
    // This will wait for the thread to be suspended
    TmpContext.ContextFlags = CONTEXT_CONTROL;
    NtGetContextThread(*ThreadDup, &TmpContext);
  }

  auto [Err, TLS] = GetThreadTLS(*ThreadDup);
  if (Err) {
    return;
  }

  {
    std::scoped_lock Lock(ThreadCreationMutex);
    auto it = Threads.find(ThreadTID);
    if (it == Threads.end()) {
      // Thread already terminated
      return;
    }

    Threads.erase(it);
    if (StatAllocHandler) {
      StatAllocHandler->DeallocateSlot(TLS.ThreadState()->ThreadStats);
    }
  }
  auto ThreadState = TLS.ThreadState();
  // Memory hooks or exceptions run by the teardown below must not use the state it frees.
  TLS.ThreadState() = nullptr;
  TLS.CpuArea() = nullptr;
  delete GetFrontendThreadData(ThreadState);

  // GDT and LDT are mirrored, only free one.
  delete[] ThreadState->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT];

  const auto CallRetStackInfo = FEX::Windows::CallRetStack::GetInfoThread(ThreadState);
  CTX->DestroyThread(ThreadState);
  FEX::Windows::CallRetStack::Free(CallRetStackInfo);
  if (Self) {
    FEX::Windows::DeinitCRTThread();
  }
}

void* BTCpuGetBopCode() {
  return BridgeInstrs::Syscall;
}

void* __wine_get_unix_opcode() {
  return BridgeInstrs::UnixCall;
}

NTSTATUS BTCpuGetContext(HANDLE Thread, HANDLE Process, void* Unknown, WOW64_CONTEXT* Context) {
  return RtlWow64GetThreadContext(Thread, Context);
}

NTSTATUS BTCpuSetContext(HANDLE Thread, HANDLE Process, void* Unknown, WOW64_CONTEXT* Context) {
  return RtlWow64SetThreadContext(Thread, Context);
}

// .seh_pushframe doesn't restore the frame pointer, so if when unwinding from RtlCaptureContext an operation is used
// that sets SP from FP, the unwound SP value will be incorrect. Wrap RtlCaptureContext so the correct FP is immediately
// restored from the stack to prevent this.
__attribute__((naked)) void BTCpuSimulate() {
  asm(".seh_proc BTCpuSimulate;"
      "sub sp, sp, #0x390;"
      ".seh_stackalloc 0x390;"
      "stp x29, x30, [sp, #-0x10]!;"
      ".seh_save_fplr_x 16;"
      ".seh_endprologue;"
      "add x0, sp, #0x10;"
      "bl RtlCaptureContext;"
      "add x0, sp, #0x10;"
      "bl BTCpuSimulateImpl;"
      "ldp x29, x30, [sp], 0x10;"
      "add sp, sp, #0x390;"
      "ret;"
      ".seh_endproc;");
}

extern "C" void BTCpuSimulateImpl(CONTEXT* entry_context) {
  const auto TLS = GetTLS();
  TLS.EntryContext() = entry_context;
  TLS.CachedCallRetSp() = TLS.ThreadState()->CurrentFrame->State.callret_sp;

  Context::LockJITContext();
  CTX->ExecuteThread(TLS.ThreadState());
  Context::UnlockJITContext();
}

NTSTATUS BTCpuSuspendLocalThread(HANDLE Thread, ULONG* Count) {
  return NtSuspendThread(Thread, Count);
}

// Returns true if exception dispatch should be halted and the execution context restored to Ptrs->Context
bool BTCpuResetToConsistentStateImpl(EXCEPTION_POINTERS* Ptrs) {
  auto* Context = Ptrs->ContextRecord;
  auto* Exception = Ptrs->ExceptionRecord;
  auto Thread = GetTLS().ThreadState();
  FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedSignalTime);

  if (Exception->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
    const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);

    if (FEX::Windows::CallRetStack::HandleAccessViolation(Thread, FaultAddress, Context->X25)) {
      return true;
    }

    if (OvercommitTracker) {
      ScopedSyscallCallback CallbackGuard(Thread ? GetFrontendThreadData(Thread) : nullptr, false);
      if (OvercommitTracker->HandleAccessViolation(FaultAddress)) {
        return true;
      }
    }
  }

  // Any exception, as the memory can be a guard page or a file that got shorter. This must not take a lock: the read can hold some.
  if (FEXCore::FaultSafeGuestRead::TryHandleFault(Context->Pc, Context->X0, Context->Lr)) {
    return true;
  }

  const bool IsDispatcher = IsDispatcherAddress(Context->Pc);
  std::optional<bool> CachedIsCodeBuffer;
  const auto GetIsCodeBuffer = [&]() -> bool {
    if (!CachedIsCodeBuffer) {
      CachedIsCodeBuffer = Thread && CTX->IsAddressInCodeBuffer(Thread, Context->Pc);
    }
    return *CachedIsCodeBuffer;
  };

  if (Exception->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
    const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);

    if (FEX::Windows::JITGuardPage::HandleJITGuardPage(Thread, reinterpret_cast<void*>(FaultAddress), Context->X,
                                                       reinterpret_cast<__uint128_t*>(Context->V), &Context->Pc)) {
      return true;
    }

    if (Thread && InvalidationTracker) {
      ScopedSyscallCallback CallbackGuard(GetFrontendThreadData(Thread), false);
      if (InvalidationTracker->MayBeRWXFault(FaultAddress)) {
        std::scoped_lock Lock(ThreadCreationMutex);
        if (InvalidationTracker->HandleRWXAccessViolation(Thread, Context->Pc, FaultAddress)) {
          FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSMCCount, 1);
          const uint64_t SMCPageSize = InvalidationTracker->GetHostPageSize();
          const uint64_t FaultBase = FaultAddress & ~(SMCPageSize - 1ULL);
          if (GetIsCodeBuffer() && !CTX->IsCurrentBlockSingleInst(Thread, Context->Pc) &&
              CTX->IsAddressInCurrentBlock(Thread, Context->Pc, FaultBase, SMCPageSize)) {
            Context::ReconstructThreadState(Thread, Context);
            LogMan::Msg::DFmt("Handled inline self-modifying code: pc: {:X} rip: {:X} fault: {:X}", Context->Pc,
                              Thread->CurrentFrame->State.rip, FaultAddress);

            // Adjust context to return to the dispatcher, reloading SRA from thread state
            const auto& Config = SignalDelegator->GetConfig();
            Context->Pc = Config.AbsoluteLoopTopAddressFillSRA;
            Context->X1 = 1; // Set ENTRY_FILL_SRA_SINGLE_INST_REG to force a single step
          } else {
            LogMan::Msg::DFmt("Handled self-modifying code: pc: {:X} fault: {:X}", Context->Pc, FaultAddress);
          }
          return true;
        }
      }

      if (IsDispatcher) {
        const auto& Fault = Thread->CurrentFrame->SynchronousFaultData;
        if (Fault.FaultToTopAndGeneratedException && Fault.Signal == FEXCore::Core::FAULT_SIGSEGV &&
            Fault.TrapNo == FEXCore::X86State::X86_TRAPNO_PF) {
          std::scoped_lock Lock(ThreadCreationMutex);
          if (InvalidationTracker->HandleStaleExecuteFault(Thread->CurrentFrame)) {
            LogMan::Msg::DFmt("Dropped an outdated NoExec block: rip: {:X}", Thread->CurrentFrame->State.rip);

            // The dispatcher has spilled the state before it raised this, so return there and look up the same address again
            Context->Pc = SignalDelegator->GetConfig().AbsoluteLoopTopAddressFillSRA;
            Context->X1 = 0; // Set ENTRY_FILL_SRA_SINGLE_INST_REG
            return true;
          }
        }
      }
    }
  }

  if (Context->Pc == reinterpret_cast<uint64_t>(&FEXCore::Assert::ForcedAssert)) {
    LogMan::Msg::DFmt("FEX: Forced assert");
    NtTerminateProcess(NtCurrentProcess(), 0x42);
  }

  if (!Thread || (!IsDispatcher && !GetIsCodeBuffer())) {
    return false;
  }

  if (Exception->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION && Context::HandleSuspendInterrupt(Thread, Context)) {
    LogMan::Msg::DFmt("Resumed from suspend");
    return true;
  }

  if (Exception->ExceptionCode == EXCEPTION_DATATYPE_MISALIGNMENT) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSIGBUSCount, 1);
    if (Context::HandleUnalignedAccess(Thread, Context, !IsDispatcher && GetIsCodeBuffer())) {
      LogMan::Msg::DFmt("Handled unaligned atomic: new pc: {:X}", Context->Pc);
      return true;
    }
  }

  LogMan::Msg::DFmt("Reconstructing context");

  WOW64_CONTEXT* WowContext = Context::ReconstructWowContext(Thread, Context, IsDispatcher);
  LogMan::Msg::DFmt("pc: {:X} eip: {:X} code: {:X}", Context->Pc, WowContext->Eip, Exception->ExceptionCode);

  auto& Fault = Thread->CurrentFrame->SynchronousFaultData;
  BOOL FirstChance = TRUE;
  EXCEPTION_RECORD GuestException =
    FEX::Windows::HandleGuestException(Fault, *Exception, WowContext->Eip, WowContext->Eax, WowContext->Ecx, FirstChance);
  if (GuestException.ExceptionCode == EXCEPTION_SINGLE_STEP) {
    WowContext->EFlags &= ~(1 << FEXCore::X86State::RFLAG_TF_RAW_LOC);
  }
  // wow64.dll will handle adjusting PC in the dispatched context after a breakpoint

  const bool CanonicalFrame =
    Context->Sp == Thread->CurrentFrame->ReturningStackLocation && Context->X28 == reinterpret_cast<uint64_t>(Thread->CurrentFrame);
  if (Context::TryDirectDispatchWow64GuestException(Thread, WowContext, GuestException, FirstChance, CanonicalFrame)) {
    const auto& Config = SignalDelegator->GetConfig();
    Context->Pc = Config.AbsoluteLoopTopAddressFillSRA;
    Context->X1 = 0; // Set ENTRY_FILL_SRA_SINGLE_INST_REG
    return true;
  }

  Context::UnlockJITContext();
  NtRaiseException(&GuestException, GetTLS().EntryContext(), FirstChance);
  return false;
}

NTSTATUS BTCpuResetToConsistentState(EXCEPTION_POINTERS* Ptrs) {
  if (Ptrs &&
      FEX::Windows::CPUFeatures::HandleAPFLGProbeException(
        Ptrs->ExceptionRecord, Ptrs->ContextRecord, [](ARM64_NT_CONTEXT* Context, BOOLEAN Alert) { return NtContinue(Context, Alert); })) {
    return STATUS_SUCCESS;
  }

  if (BTCpuResetToConsistentStateImpl(Ptrs)) {
    NtContinue(Ptrs->ContextRecord, FALSE);
  }

  return STATUS_SUCCESS;
}

void BTCpuFlushInstructionCache2(const void* Address, SIZE_T Size) {
  InvalidateMemoryWriteRange(Address, Size);
}

void BTCpuFlushInstructionCacheHeavy(const void* Address, SIZE_T Size) {
  InvalidateMemoryWriteRange(Address, Size);
}

void BTCpuNotifyMemoryDirty(void* Address, SIZE_T Size) {
  InvalidateMemoryWriteRange(Address, Size);
}

void BTCpuNotifyMemoryAlloc(void* Address, SIZE_T Size, ULONG Type, ULONG Prot, BOOL After, ULONG Status) {
  if (!InvalidationTracker) {
    return;
  }

  // MEM_RESET(_UNDO) ignores the passed permissions.
  // MEM_RESERVE without MEM_COMMIT does not make the memory executable or usable yet.
  const bool ProtIgnored = (Type & (MEM_RESET | MEM_RESET_UNDO)) != 0 || (Type & (MEM_COMMIT | MEM_RESERVE)) == MEM_RESERVE;
  auto* FrontendData = GetCurrentFrontendThreadData();
  if (!After) {
    if (FrontendData) {
      EnterSyscallCallback(FrontendData);
      FrontendData->AllocNotifyMode =
        MemoryNotify.BeginAlloc(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), Prot, ProtIgnored);
    } else {
      MemoryNotify.LockExclusive();
    }
  } else {
    const auto Mode = FrontendData ? FrontendData->AllocNotifyMode : FEX::Windows::MemoryNotifyLock<std::mutex>::Mode::Exclusive;
    MemoryNotify.EndAlloc(*InvalidationTracker, Mode, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), Prot,
                          !Status && !ProtIgnored);
    LeaveSyscallCallback(FrontendData);
  }
}

void BTCpuNotifyMemoryProtect(void* Address, SIZE_T Size, ULONG NewProt, BOOL After, ULONG Status) {
  if (!InvalidationTracker) {
    return;
  }

  auto* FrontendData = GetCurrentFrontendThreadData();
  if (!After) {
    if (FrontendData) {
      EnterSyscallCallback(FrontendData);
      FrontendData->ProtectNotifyMode =
        MemoryNotify.BeginProtect(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), NewProt);
    } else {
      MemoryNotify.LockExclusive();
    }
  } else {
    const auto Mode = FrontendData ? FrontendData->ProtectNotifyMode : FEX::Windows::MemoryNotifyLock<std::mutex>::Mode::Exclusive;
    MemoryNotify.EndProtect(*InvalidationTracker, Mode, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), NewProt, !Status);
    LeaveSyscallCallback(FrontendData);
  }
}

void BTCpuNotifyMemoryFree(void* Address, SIZE_T Size, ULONG FreeType, BOOL After, ULONG Status) {
  if (!InvalidationTracker) {
    return;
  }

  auto* FrontendData = GetCurrentFrontendThreadData();
  if (!After) {
    EnterSyscallCallback(FrontendData);
    MemoryNotify.BeginFree();
  } else {
    MemoryNotify.EndFree(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), !Status);
    LeaveSyscallCallback(FrontendData);
  }
}

NTSTATUS BTCpuNotifyMapViewOfSection(void* Unk1, void* Address, void* Unk2, SIZE_T Size, ULONG AllocType, ULONG Prot) {
  if (!InvalidationTracker) {
    return STATUS_SUCCESS;
  }

  ScopedSyscallCallback CallbackGuard(GetCurrentFrontendThreadData());
  // Exclusive: a free's after-hook for this range may still be pending.
  MemoryNotify.LockExclusive();
  HandleImageMap(reinterpret_cast<uint64_t>(Address));
  MemoryNotify.UnlockExclusive();
  return STATUS_SUCCESS;
}

void BTCpuNotifyUnmapViewOfSection(void* Address, BOOL After, ULONG Status) {
  if (!InvalidationTracker) {
    return;
  }

  auto* FrontendData = GetCurrentFrontendThreadData();
  if (!After) {
    const auto UnmapLocked = [&] {
      auto [Start, Size] = InvalidationTracker->InvalidateContainingSection(reinterpret_cast<uint64_t>(Address), true);
      if (Size) {
        HandleImageUnmap(Start, Size);
      }
    };
    if (FrontendData) {
      EnterSyscallCallback(FrontendData);
      FrontendData->UnmapNotifyMode = MemoryNotify.BeginUnmap(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), UnmapLocked);
    } else {
      MemoryNotify.LockExclusive();
      UnmapLocked();
    }
  } else {
    const auto Mode = FrontendData ? FrontendData->UnmapNotifyMode : FEX::Windows::MemoryNotifyLock<std::mutex>::Mode::Exclusive;
    MemoryNotify.EndUnmap(*InvalidationTracker, Mode);
    LeaveSyscallCallback(FrontendData);
  }
}

void BTCpuNotifyReadFile(HANDLE Handle, void* Address, SIZE_T Size, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetTLS().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  // See arm64ec `BTCpu64NotifyReadFile` for why this is like this.
  if (After && Status == STATUS_SUCCESS && Size) {
    ScopedSyscallCallback CallbackGuard(GetFrontendThreadData(ThreadState));
    MemoryNotify.NotifyWritten(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size));
  }
}

void BTCpuNotifyProcessExecuteFlagsChange(ULONG Flags) {
  if (!InvalidationTracker) {
    return;
  }

  ScopedSyscallCallback CallbackGuard(GetCurrentFrontendThreadData());
  // Changes to what IsExecutableProt returns must be made under LockExclusive.
  MemoryNotify.LockExclusive();
  InvalidationTracker->HandleProcessExecuteFlagsChange(Flags);
  MemoryNotify.UnlockExclusive();
}

BOOLEAN WINAPI BTCpuIsProcessorFeaturePresent(UINT Feature) {
  return CPUFeatures->IsFeaturePresent(Feature) ? TRUE : FALSE;
}

void BTCpuUpdateProcessorInformation(SYSTEM_CPU_INFORMATION* Info) {
  CPUFeatures->UpdateInformation(Info);
}
