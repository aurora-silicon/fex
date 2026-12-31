// SPDX-License-Identifier: MIT
/*
$info$
tags: Bin|ARM64EC
desc: Implements the ARM64EC BT module API using FEXCore
$end_info$
*/

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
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
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include "Windows/Common/Allocator.h"
#include "Windows/Common/Arm64ECExceptionDispatch.h"
#include "Windows/Common/Arm64ECFPCRState.h"
#include "Windows/Common/EnvironmentVariablesHandling.h"
#include "Windows/Common/FEXUnixLib.h"
#include "Windows/Common/SuspendAllThreads.h"
#include "Windows/Common/MemoryNotifyLock.h"
#include "Windows/Common/SharedMutex.h"
#include "Common/CallRetStack.h"
#include "Common/JITGuardPage.h"
#include "Common/Config.h"
#include "Common/Exception.h"
#include "Common/ImageTracker.h"
#include "Common/InvalidationTracker.h"
#include "Common/Threads.h"
#include "Common/OvercommitTracker.h"
#include "Common/TSOHandlerConfig.h"
#include "Common/CPUFeatures.h"
#include "Common/Logging.h"
#include "Common/Module.h"
#include "Common/CRT/CRT.h"
#include "Common/PortabilityInfo.h"
#include "Common/Handle.h"
#include "DummyHandlers.h"
#include "BTInterface.h"
#include "Windows/Common/SHMStats.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <ntstatus.h>
#include <windef.h>
#include <winternl.h>
#include <winnt.h>
#include <wine/debug.h>

namespace Exception {
class ECSyscallHandler;
}

extern "C" {
extern IMAGE_DOS_HEADER __ImageBase; // Provided by the linker

extern void* RetToEntryThunk;
extern void* ExitFunctionEC;
extern void* ExitFunctionECDirect;
extern void* ExitFunctionECReturn;
extern void* ExitFunctionECFused_Void4;
extern void* ExitFunctionECFused_Int4;
extern void* ExitFunctionECFused_Void5;
extern void* ExitFunctionECFused_Int5;
extern void* ExitFunctionECFused_Void6;
extern void* ExitFunctionECFused_Int6;
extern void* ExitFunctionECFused_Void7;
extern void* ExitFunctionECFused_Int7;
extern void* ExitFunctionECFused_Void8;
extern void* ExitFunctionECFused_Int8;
extern void* ExitFunctionECFused_VoidFmovS0S1;
extern void* ExitFunctionECFused_IntFmovS0S1;
extern void* ExitFunctionECFused_VoidFmovS0S1_S1S2;
extern void* ExitFunctionECFused_IntFmovS0S1_S1S2;
extern void* ExitFunctionECFused_VoidFmovS0S1_S1S2_S2S3;
extern void* ExitFunctionECFused_IntFmovS0S1_S1S2_S2S3;
extern void* ExitFunctionECFused_VoidFmovS0S2;
extern void* ExitFunctionECFused_IntFmovS0S2;
extern void* ExitFunctionECFused_VoidFmovS0S2_S1S3;
extern void* ExitFunctionECFused_IntFmovS0S2_S1S3;
extern void* ExitFunctionECFused_VoidFmovS0S3;
extern void* ExitFunctionECFused_IntFmovS0S3;
extern void* ExitFunctionECFused_VoidFmovD0D1;
extern void* ExitFunctionECFused_IntFmovD0D1;
extern void* ExitFunctionECFused_VoidFmovD0D1_D1D2;
extern void* ExitFunctionECFused_VoidFmovD0D2;
extern void* ExitFunctionECFused_Sret0;
extern void* ExitFunctionECFused_Sret1;
extern void* ExitFunctionECFused_Sret2;
extern void* ExitFunctionECFused_Sret3;
extern void* ExitFunctionECFusedNoFP_Void4;
extern void* ExitFunctionECFusedNoFP_Int4;
extern void* ExitFunctionECFusedNoFP_Void5;
extern void* ExitFunctionECFusedNoFP_Int5;
extern void* ExitFunctionECFusedNoFP_Void6;
extern void* ExitFunctionECFusedNoFP_Int6;
extern void* ExitFunctionECFusedNoFP_Void7;
extern void* ExitFunctionECFusedNoFP_Int7;
extern void* ExitFunctionECFusedNoFP_Void8;
extern void* ExitFunctionECFusedNoFP_Int8;
extern void* ExitFunctionECFusedNoFP_Sret0;
extern void* ExitFunctionECFusedNoFP_Sret1;
extern void* ExitFunctionECFusedNoFP_Sret2;
extern void* ExitFunctionECFusedNoFP_Sret3;
extern void* ExitFunctionECFusedNoFPCR_Void4;
extern void* ExitFunctionECFusedNoFPCR_Int4;
extern void* ExitFunctionECFusedNoFPCR_Void5;
extern void* ExitFunctionECFusedNoFPCR_Int5;
extern void* ExitFunctionECFusedNoFPCR_Void6;
extern void* ExitFunctionECFusedNoFPCR_Int6;
extern void* ExitFunctionECFusedNoFPCR_Void7;
extern void* ExitFunctionECFusedNoFPCR_Int7;
extern void* ExitFunctionECFusedNoFPCR_Void8;
extern void* ExitFunctionECFusedNoFPCR_Int8;
extern void* ExitFunctionECFusedNoFPCR_Sret0;
extern void* ExitFunctionECFusedNoFPCR_Sret1;
extern void* ExitFunctionECFusedNoFPCR_Sret2;
extern void* ExitFunctionECFusedNoFPCR_Sret3;
extern void* CheckCall;
extern void* ExitFunctionSuspendPoint;
extern void* ExitFunctionSuspendResumePoint;
extern uint64_t SyscallTable[];
extern uint64_t SyscallTableEnd[];

static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp) == 0xb0, "Module.S RetToEntryThunk callret_sp offset mismatch");
static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_use) == 0xb8, "Module.S RetToEntryThunk callret_use offset mismatch");
static_assert(offsetof(FEXCore::Core::CpuStateFrame, SuspendDoorbell) == 0x530, "Module.S ExitFunctionEC SuspendDoorbell offset mismatch");
static_assert(offsetof(FEXCore::Core::CpuStateFrame, AFPActive) == 0x534, "Module.S ExitFunctionEC AFPActive offset mismatch");
static_assert(offsetof(CHPE_V2_CPU_AREA_INFO, InSimulation) == 0x0, "Module.S InSimulation offset mismatch");
static_assert(offsetof(CHPE_V2_CPU_AREA_INFO, EmulatorStackBase) == 0x8, "Module.S EmulatorStackBase offset mismatch");
static_assert(offsetof(CHPE_V2_CPU_AREA_INFO, EmulatorData) == 0x30, "Module.S EmulatorData[0] offset mismatch");

void* X64ReturnInstr; // See Module.S
uintptr_t NtDllBase;
uint32_t RetToEntryFastReturnEnabled; // Non-zero when RetToEntryThunk can fast-return via CallRetStack[0]

// Exports on ARM64EC point to x64 fast forward sequences to allow for redirecting to the JIT if functions are hotpatched. This LUT is from their addresses to the relative addresses of the native code exports.
uint32_t* NtDllRedirectionLUT;
uint32_t NtDllRedirectionLUTSize;

// Wine doesn't support issuing direct system calls with SVC, and like Windows it also doesn't have 'stable' syscall numbers
void* WineSyscallDispatcher;
uint64_t WineNtContinueSyscallId;
uint64_t WineNtAllocateVirtualMemorySyscallId;
uint64_t WineNtProtectVirtualMemorySyscallId;
uint64_t WineNtRaiseExceptionSyscallId;

NTSTATUS NtContinueNative(ARM64_NT_CONTEXT* NativeContext, BOOLEAN Alert);
NTSTATUS NtAllocateVirtualMemoryNative(HANDLE, PVOID*, ULONG_PTR, SIZE_T*, ULONG, ULONG);
NTSTATUS NtProtectVirtualMemoryNative(HANDLE, PVOID*, SIZE_T*, ULONG, ULONG*);
NTSTATUS NtRaiseExceptionNative(EXCEPTION_RECORD*, ARM64_NT_CONTEXT*, BOOL);
static fextl::string AppConfigName {};

[[noreturn]]
void JumpSetStack(uintptr_t PC, uintptr_t SP);
[[noreturn]]
void ResumeSimulation();
}

struct ThreadCPUArea {
  static constexpr size_t TEBCPUAreaOffset = 0x1788;
  CHPE_V2_CPU_AREA_INFO* Area;

  explicit ThreadCPUArea(_TEB* TEB)
    : Area(*reinterpret_cast<CHPE_V2_CPU_AREA_INFO**>(reinterpret_cast<uintptr_t>(TEB) + TEBCPUAreaOffset)) {}

  uint64_t& EmulatorStackLimit() const {
    return Area->EmulatorStackLimit;
  }

  uint64_t& EmulatorStackBase() const {
    return Area->EmulatorStackBase;
  }

  ARM64EC_NT_CONTEXT& ContextAmd64() const {
    return *Area->ContextAmd64;
  }

  FEXCore::Core::CpuStateFrame*& StateFrame() const {
    return reinterpret_cast<FEXCore::Core::CpuStateFrame*&>(Area->EmulatorData[0]);
  }

  FEXCore::Core::InternalThreadState*& ThreadState() const {
    return reinterpret_cast<FEXCore::Core::InternalThreadState*&>(Area->EmulatorData[1]);
  }

  uint64_t& DispatcherLoopTopEnterEC() const {
    return reinterpret_cast<uint64_t&>(Area->EmulatorData[2]);
  }

  uint64_t& DispatcherLoopTopEnterECFillSRA() const {
    return reinterpret_cast<uint64_t&>(Area->EmulatorData[3]);
  }
};

struct FrontendThreadData {
  FEX::Windows::ScopedHandle ThreadHandle;
  bool InLockedRWXRead {};
  // Passed from the NotifyMemoryAlloc / NotifyMemoryProtect / NotifyUnmapViewOfSection before-hooks to their after-hooks.
  FEX::Windows::MemoryNotifyLock<std::recursive_mutex>::Mode AllocNotifyMode {};
  FEX::Windows::MemoryNotifyLock<std::recursive_mutex>::Mode ProtectNotifyMode {};
  FEX::Windows::MemoryNotifyLock<std::recursive_mutex>::Mode UnmapNotifyMode {};
  FEX::Windows::ARM64EC::PendingConsistentExceptionState PendingConsistentException {};
  uint64_t CachedTeb {};
  uint16_t CachedGsIdx {};
  bool GsGdtInitialized {};
  FrontendThreadData(FEX::Windows::ScopedHandle&& ThreadHandle)
    : ThreadHandle {std::move(ThreadHandle)} {}
};

namespace {
fextl::unique_ptr<FEXCore::Context::Context> CTX;
bool HostSupportsAVX {false};
fextl::unique_ptr<FEX::DummyHandlers::DummySignalDelegator> SignalDelegator;
fextl::unique_ptr<Exception::ECSyscallHandler> SyscallHandler;
fextl::unique_ptr<FEX::Windows::StatAlloc> StatAllocHandler;
std::optional<FEX::Windows::InvalidationTracker> InvalidationTracker;
std::optional<FEX::Windows::CPUFeatures> CPUFeatures;
std::optional<FEX::Windows::OvercommitTracker> OvercommitTracker;
std::optional<FEX::Windows::ImageTracker> ImageTracker;

std::recursive_mutex ThreadCreationMutex;
// Map of TIDs to their FEX thread state, `ThreadCreationMutex` must be locked when accessing
std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*> Threads;
// Orders the memory notifications, see MemoryNotifyLock.h. Taken before ThreadCreationMutex.
FEX::Windows::MemoryNotifyLock<std::recursive_mutex> MemoryNotify {ThreadCreationMutex};

std::pair<NTSTATUS, ThreadCPUArea> GetThreadCPUArea(HANDLE Thread) {
  THREAD_BASIC_INFORMATION Info;
  const NTSTATUS Err = NtQueryInformationThread(Thread, ThreadBasicInformation, &Info, sizeof(Info), nullptr);
  return {Err, ThreadCPUArea(reinterpret_cast<_TEB*>(Info.TebBaseAddress))};
}

ThreadCPUArea GetCPUArea() {
  return ThreadCPUArea(NtCurrentTeb());
}

FrontendThreadData* GetFrontendThreadData(FEXCore::Core::InternalThreadState* Thread) {
  return static_cast<FrontendThreadData*>(Thread->FrontendPtr);
}

bool IsEmulatorStackAddress(const ThreadCPUArea CPUArea, uint64_t Address) {
  return Address <= CPUArea.EmulatorStackBase() && Address >= CPUArea.EmulatorStackLimit();
}

bool IsDispatcherAddress(uint64_t Address) {
  const auto& Config = SignalDelegator->GetConfig();
  return Address >= Config.DispatcherBegin && Address < Config.DispatcherEnd;
}


std::atomic<uint32_t> NtDllChpeDispatchICallRva {0};
std::atomic<uint32_t> NtDllChpeDispatchICallCfgRva {0};

void FillNtDllLUTs(HMODULE NtDll) {
  ULONG Size;
  const auto* LoadConfig =
    reinterpret_cast<_IMAGE_LOAD_CONFIG_DIRECTORY64*>(RtlImageDirectoryEntryToData(NtDll, true, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &Size));
  const auto* CHPEMetadata = reinterpret_cast<IMAGE_ARM64EC_METADATA*>(LoadConfig->CHPEMetadataPointer);
  NtDllChpeDispatchICallRva.store(static_cast<uint32_t>(CHPEMetadata->__os_arm64x_dispatch_icall), std::memory_order_release);
  NtDllChpeDispatchICallCfgRva.store(static_cast<uint32_t>(CHPEMetadata->__os_arm64x_dispatch_icall_cfg), std::memory_order_release);
  const auto* RedirectionTableBegin = reinterpret_cast<IMAGE_ARM64EC_REDIRECTION_ENTRY*>(NtDllBase + CHPEMetadata->RedirectionMetadata);
  const auto* RedirectionTableEnd = RedirectionTableBegin + CHPEMetadata->RedirectionMetadataCount;

  NtDllRedirectionLUTSize = std::prev(RedirectionTableEnd)->Source + 1;

  SIZE_T AllocSize = NtDllRedirectionLUTSize * sizeof(uint32_t);
  NtAllocateVirtualMemoryNative(NtCurrentProcess(), reinterpret_cast<void**>(&NtDllRedirectionLUT), 0, &AllocSize, MEM_COMMIT | MEM_RESERVE,
                                PAGE_READWRITE);
  for (auto It = RedirectionTableBegin; It != RedirectionTableEnd; It++) {
    NtDllRedirectionLUT[It->Source] = It->Destination;
  }
}

template<typename T>
void WriteModuleRVA(HMODULE Module, LONG RVA, T Data) {
  if (!RVA) {
    return;
  }

  void* Address = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Module) + RVA);
  void* ProtAddress = Address;
  SIZE_T ProtSize = sizeof(T);
  ULONG Prot;
  NtProtectVirtualMemoryNative(NtCurrentProcess(), &ProtAddress, &ProtSize, PAGE_READWRITE, &Prot);
  *reinterpret_cast<T*>(Address) = Data;
  NtProtectVirtualMemoryNative(NtCurrentProcess(), &ProtAddress, &ProtSize, Prot, nullptr);
}

void PatchCallChecker() {
  // See the comment for CheckCall in Module.S for why this is necessary
  const auto Module = reinterpret_cast<HMODULE>(&__ImageBase);
  ULONG Size;
  const auto* LoadConfig =
    reinterpret_cast<_IMAGE_LOAD_CONFIG_DIRECTORY64*>(RtlImageDirectoryEntryToData(Module, true, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &Size));
  const auto* CHPEMetadata = reinterpret_cast<IMAGE_ARM64EC_METADATA*>(LoadConfig->CHPEMetadataPointer);
  WriteModuleRVA(Module, CHPEMetadata->__os_arm64x_dispatch_call, &CheckCall);
  WriteModuleRVA(Module, CHPEMetadata->__os_arm64x_dispatch_icall, &CheckCall);
  WriteModuleRVA(Module, CHPEMetadata->__os_arm64x_dispatch_icall_cfg, &CheckCall);
}

// Fills in the syscall numbers necessary to call *Native variants of syscalls from FEX under wine.
void ParseWineSyscallNumbers(HMODULE NtDll) {
  ULONG Size;
  const auto* Exports = reinterpret_cast<IMAGE_EXPORT_DIRECTORY*>(RtlImageDirectoryEntryToData(NtDll, true, IMAGE_DIRECTORY_ENTRY_EXPORT, &Size));
  const auto* NameTable = reinterpret_cast<uint32_t*>(NtDllBase + Exports->AddressOfNames);
  const auto* FunctionTable = reinterpret_cast<uint32_t*>(NtDllBase + Exports->AddressOfFunctions);
  const auto* OrdinalTable = reinterpret_cast<uint16_t*>(NtDllBase + Exports->AddressOfNameOrdinals);
  struct SyscallEntry {
    const char* Name;
    uint32_t RVA;

    bool operator<(const SyscallEntry& Other) const {
      return RVA < Other.RVA;
    }
  };

  // Cannot use any syscalls at this stage, so rely on a stack-allocated array
  std::array<SyscallEntry, 0x200> SyscallTable;
  auto SyscallTableEnd = SyscallTable.begin();

  // Windows/Wine orders syscalls in memory by their ID, take advantage of that to find the syscall indices for those
  // which we need to manually issue. Note that all functions starting with Nt besides NtGetTickCount are syscalls.
  for (uint32_t Idx = 0; Idx < Exports->NumberOfNames; Idx++) {
    const char* Name = reinterpret_cast<const char*>(NtDllBase + NameTable[Idx]);
    if (Name[0] == 'N' && Name[1] == 't' && strcmp(Name, "NtGetTickCount") != 0) {
      *SyscallTableEnd++ = {Name, FunctionTable[OrdinalTable[Idx]]};
    }
  }

  // Sort such that index 0 is now syscall 0, etc
  std::sort(SyscallTable.begin(), SyscallTableEnd);

  for (auto it = SyscallTable.begin(); it != SyscallTableEnd; it++) {
    uint32_t CurSyscallId = static_cast<uint32_t>(std::distance(SyscallTable.begin(), it));
    if (strcmp(it->Name, "NtContinue") == 0) {
      WineNtContinueSyscallId = CurSyscallId;
    } else if (strcmp(it->Name, "NtAllocateVirtualMemory") == 0) {
      WineNtAllocateVirtualMemorySyscallId = CurSyscallId;
    } else if (strcmp(it->Name, "NtProtectVirtualMemory") == 0) {
      WineNtProtectVirtualMemorySyscallId = CurSyscallId;
    } else if (strcmp(it->Name, "NtRaiseException") == 0) {
      WineNtRaiseExceptionSyscallId = CurSyscallId;
    }
  }
}

uint64_t GetNTSyscallNo(HMODULE NtDll, const char* ExportName) {
  ULONG LoadConfigSize;
  const _IMAGE_LOAD_CONFIG_DIRECTORY64* NtDllLoadConfig = reinterpret_cast<_IMAGE_LOAD_CONFIG_DIRECTORY64*>(
    RtlImageDirectoryEntryToData(NtDll, true, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &LoadConfigSize));

  const IMAGE_ARM64EC_METADATA* NtDllARM64ECMetadata = reinterpret_cast<IMAGE_ARM64EC_METADATA*>(NtDllLoadConfig->CHPEMetadataPointer);

  // This redirection table stores a mapping from x64 entry points for fast forward sequences,
  // to the real ARM64EC implementation of the function.
  const IMAGE_ARM64EC_REDIRECTION_ENTRY* RedirectionTableBegin =
    reinterpret_cast<IMAGE_ARM64EC_REDIRECTION_ENTRY*>(NtDllBase + NtDllARM64ECMetadata->RedirectionMetadata);
  const IMAGE_ARM64EC_REDIRECTION_ENTRY* RedirectionTableEnd = RedirectionTableBegin + NtDllARM64ECMetadata->RedirectionMetadataCount;

  // Walk through the table until we find an entry matching the x64 FFS.
  const uintptr_t x64FFS = reinterpret_cast<uintptr_t>(GetProcAddress(NtDll, ExportName)) - NtDllBase;
  uintptr_t ARM64ECImplementation = 0;
  for (const IMAGE_ARM64EC_REDIRECTION_ENTRY* RedirectionEntry = RedirectionTableBegin; RedirectionEntry != RedirectionTableEnd;
       RedirectionEntry++) {
    if (RedirectionEntry->Source == x64FFS) {
      ARM64ECImplementation = NtDllBase + RedirectionEntry->Destination;
      break;
    }
  }

  // Now walk through the syscall FFS table and find which entry points to the ARM64EC implementation
  // we found in the previous table. The index of this entry in that table will be the syscall number.
  const uintptr_t* SyscallImplementationTable = reinterpret_cast<uintptr_t*>(GetProcAddress(NtDll, "__arm64ec_syscall_ffs"));
  const uint32_t* SyscallImplementationCount = reinterpret_cast<uint32_t*>(GetProcAddress(NtDll, "__arm64ec_syscall_ffs_size"));
  if (!ARM64ECImplementation || !SyscallImplementationTable || !SyscallImplementationCount) {
    return -1;
  }

  for (uint64_t SyscallNo = 0; SyscallNo < *SyscallImplementationCount; SyscallNo++) {
    if (SyscallImplementationTable[SyscallNo] == ARM64ECImplementation) {
      return SyscallNo;
    }
  }
  return -1;
}

// Syscall thunks may have been patched before FEX has loaded, the default call checker installed by ntdll into FEX will
// try to invoke the JIT when calling such patched syscalls but this obviously doesn't work before FEX is initalised.
// This function parses ntdll and sets up a custom call checker to prevent this, as such it must avoid using any syscall
// thunks itself.
bool InitSyscalls() {
  // The ntdll exports called by GetModuleHandle/GetProcAddress aren't known to be patched before JIT init by any current
  // software so are safe to call, but if that changes the loader structures in the PEB could be parsed manually.
  const auto NtDll = GetModuleHandleW(L"ntdll.dll");
  NtDllBase = reinterpret_cast<uintptr_t>(NtDll);

  const auto WineSyscallDispatcherPtr = reinterpret_cast<void**>(GetProcAddress(NtDll, "__wine_syscall_dispatcher"));
  if (WineSyscallDispatcherPtr) {
    WineSyscallDispatcher = *WineSyscallDispatcherPtr;
    ParseWineSyscallNumbers(NtDll);
  } else {
    // NT syscall numbers may change between versions, so we need to find the numbers
    // for the syscalls we need ahead of time.
    WineNtContinueSyscallId = GetNTSyscallNo(NtDll, "NtContinue");
    WineNtAllocateVirtualMemorySyscallId = GetNTSyscallNo(NtDll, "NtAllocateVirtualMemory");
    WineNtProtectVirtualMemorySyscallId = GetNTSyscallNo(NtDll, "NtProtectVirtualMemory");
    WineNtRaiseExceptionSyscallId = GetNTSyscallNo(NtDll, "NtRaiseException");

    // Fail if the syscall number we found is beyond the bounds
    // of our static table. This is almost certainly not going
    // to happen, but failing here will make debugging easier later on.
    const uint64_t SyscallTableSize = SyscallTableEnd - SyscallTable;
    if (std::max({WineNtContinueSyscallId, WineNtAllocateVirtualMemorySyscallId, WineNtProtectVirtualMemorySyscallId,
                  WineNtRaiseExceptionSyscallId}) >= SyscallTableSize) {
      return false;
    }
  }

  FillNtDllLUTs(NtDll);
  PatchCallChecker();
  return true;
}

bool AsciiIEquals(const char* A, const char* B);
void RegisterKernelFastQPCAtImageMapLocked(uintptr_t Base, const char* ModuleName);
void InvalidateChpeMetaCache(uint64_t Start, uint64_t Size);
void BumpNoFPMemoryMutationEpoch();

void HandleImageMap(uint64_t Address, bool MainImage = false) {
  InvalidateChpeMetaCache(Address, FEXCore::Utils::FEX_PAGE_SIZE);
  fextl::string ModulePath = FEX::Windows::GetSectionFilePath(Address);
  fextl::string ModuleName = fextl::string {FEX::Windows::BaseName(ModulePath)};
  InvalidationTracker->HandleImageMap(ModuleName, Address);
  ImageTracker->HandleImageMap(ModulePath, Address, MainImage);
  BumpNoFPMemoryMutationEpoch();
  if (!MainImage && (AsciiIEquals(ModuleName.c_str(), "kernelbase.dll") || AsciiIEquals(ModuleName.c_str(), "kernel32.dll"))) {
    RegisterKernelFastQPCAtImageMapLocked(static_cast<uintptr_t>(Address), ModuleName.c_str());
  }
}

void PruneUnmappedArm64ECStateLocked(uint64_t Address, uint64_t Size);

void HandleImageUnmap(uint64_t Address, uint64_t Size) {
  PruneUnmappedArm64ECStateLocked(Address, Size);
  ImageTracker->HandleImageUnmap(Address, Size);
}

struct FastLeafEntry {
  uint64_t NativeECAddr {};
  uint64_t ResolvedNativeECAddr {};
  uint64_t FFSAddr {};
  uint32_t VerifiedBodySize {};
  FEXCore::HLE::Arm64ECFastLeafKind Kind {FEXCore::HLE::Arm64ECFastLeafKind::None};
  uint8_t HopCount {};
  bool CrossDll {false};
  std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> HopTargetAddr {};
  std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> IatSlotAddr {};
  std::array<uint8_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> HopSiteBytes {};
  uint64_t TargetFfsAddr {};
  uint64_t IcallHelperAddr {};
  uint64_t IcallCheckSlotAddr {};
  // FNV-1a of the 14-byte FFS, hop wrapper instructions, IAT slot values, optional
  // __icall_helper_arm64ec / CHPE check slot / target FFS, and first CodeHashLen
  // bytes of the resolved native body, taken at registration. A revoked entry comes back only if
  // its pages are execute-read / read-only again and this matches.
  uint64_t CodeHash {};
  uint32_t CodeHashLen {};
  // Set when a revoke covered the native body, hop wrapper, or IAT page. The target may have
  // changed, and x64 code other than the FFS block may branch to it directly, so this revoke is
  // kind-wide and never undone.
  std::atomic<bool> NativeRevoked {false};
  std::atomic<bool> Active {false};
  // Set when the owning DLL image (or a resolved cross-DLL target/IAT image) is unmapped so
  // unloading an unrelated DLL never trips RevokedFastLeafMask.
  std::atomic<bool> Unmapped {false};
  // Intrusive singly-linked hash chain (entry index + 1, 0 = end) for lock-free O(1) lookup by NativeECAddr.
  // Written once before publishing FastLeafBucketHead with release ordering; immutable thereafter.
  uint16_t NextInBucket {0};
};

constexpr size_t FastLeafFFSLength = 14;

struct PageInterval {
  uint64_t Start;
  uint64_t End;
};

PageInterval PageIntervalFor(uint64_t Address, uint64_t Size) {
  const uint64_t Len = Size ? Size : 1;
  const uint64_t Start = Address & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t RawEnd = Address + Len;
  if (RawEnd < Address || RawEnd > (~uint64_t {0} - (FEXCore::Utils::FEX_PAGE_SIZE - 1))) {
    return {Start, ~uint64_t {0}};
  }
  return {Start, FEXCore::AlignUp(RawEnd, FEXCore::Utils::FEX_PAGE_SIZE)};
}

bool IntervalsOverlap(PageInterval A, PageInterval B) {
  return A.Start < B.End && A.End > B.Start;
}

constexpr bool IsDirectLeafKind(FEXCore::HLE::Arm64ECFastLeafKind Kind) {
  return FEXCore::HLE::IsDirectArm64ECFastLeafKind(Kind);
}

// Direct leaves and inline TEB/TLS leaves revoke per-entry when only their x64 `.hexpthk` FFS page
// is touched (`HasFFS && !NativeHit`): every caller reaching the leaf through that FFS has the FFS
// page in its CodePages, so invalidating only the leaf's pages suffices without setting the
// kind-wide RevokedFastLeafMask or triggering a global JIT code drop. A native/hop/IAT modification
// still revokes the entire kind permanently and forces a global JIT drop for inline TEB/TLS leaves.
constexpr bool UsesPerEntryFfsRevocation(FEXCore::HLE::Arm64ECFastLeafKind Kind) {
  return IsDirectLeafKind(Kind) || FEXCore::HLE::IsArm64ECInlineTEBLeafKind(Kind);
}

uint64_t HashLeafCode(uintptr_t FFS, const FEXCore::Arm64ECFastLeafHopChain& Chain, uint32_t ResolvedLen) {
  uint64_t Hash = 0xcbf29ce484222325ULL;
  const auto Mix = [&Hash](const uint8_t* Bytes, size_t Len) {
    for (size_t i = 0; i < Len; ++i) {
      Hash = (Hash ^ Bytes[i]) * 0x100000001b3ULL;
    }
  };
  if (FFS != 0) {
    Mix(reinterpret_cast<const uint8_t*>(FFS), FastLeafFFSLength);
  }
  uint64_t CurSite = Chain.EntryAddr;
  for (uint8_t h = 0; h < Chain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
    Mix(reinterpret_cast<const uint8_t*>(CurSite), Chain.HopSiteBytes[h]);
    if (Chain.IatSlotAddr[h] != 0) {
      uint64_t SlotVal {};
      std::memcpy(&SlotVal, reinterpret_cast<const void*>(Chain.IatSlotAddr[h]), sizeof(SlotVal));
      Mix(reinterpret_cast<const uint8_t*>(&SlotVal), sizeof(SlotVal));
    }
    CurSite = Chain.HopTargetAddr[h];
  }
  if (Chain.IcallHelperAddr != 0) {
    Mix(reinterpret_cast<const uint8_t*>(Chain.IcallHelperAddr), 28);
  }
  if (Chain.IcallCheckSlotAddr != 0) {
    uint64_t CheckVal {};
    std::memcpy(&CheckVal, reinterpret_cast<const void*>(Chain.IcallCheckSlotAddr), sizeof(CheckVal));
    Mix(reinterpret_cast<const uint8_t*>(&CheckVal), sizeof(CheckVal));
  }
  if (Chain.TargetFfsAddr != 0) {
    Mix(reinterpret_cast<const uint8_t*>(Chain.TargetFfsAddr), FastLeafFFSLength);
  }
  Mix(reinterpret_cast<const uint8_t*>(Chain.ResolvedAddr), ResolvedLen);
  return Hash;
}

FEXCore::Arm64ECFastLeafHopChain MakeHopChainFromEntry(const FastLeafEntry& Entry) {
  FEXCore::Arm64ECFastLeafHopChain Chain {};
  Chain.EntryAddr = Entry.NativeECAddr;
  Chain.ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
  Chain.HopCount = Entry.HopCount;
  Chain.HopTargetAddr = Entry.HopTargetAddr;
  Chain.IatSlotAddr = Entry.IatSlotAddr;
  Chain.HopSiteBytes = Entry.HopSiteBytes;
  Chain.TargetFfsAddr = Entry.TargetFfsAddr;
  Chain.IcallHelperAddr = Entry.IcallHelperAddr;
  Chain.IcallCheckSlotAddr = Entry.IcallCheckSlotAddr;
  return Chain;
}

constexpr size_t MAX_ARM64EC_FAST_LEAVES = 2048;
constexpr size_t FAST_LEAF_HASH_BUCKETS = 4096;
static_assert((FAST_LEAF_HASH_BUCKETS & (FAST_LEAF_HASH_BUCKETS - 1)) == 0);
std::array<FastLeafEntry, MAX_ARM64EC_FAST_LEAVES> FastLeafEntries {};
// Lock-free open hash index mapping NativeECAddr -> newest FastLeafEntries index + 1 (0 = empty).
std::array<std::atomic<uint16_t>, FAST_LEAF_HASH_BUCKETS> FastLeafBucketHead {};
std::atomic<size_t> FastLeafCount {0};
// Compact append-only list of FastLeafEntries indices that track an IAT or CHPE icall check slot,
// paired with a 1024-bit (128-byte) lock-free page bloom filter so NotifyMemoryProtect / Free /
// FlushInstructionCache skip scanning unrelated ranges in O(1).
std::array<uint16_t, MAX_ARM64EC_FAST_LEAVES> FastLeafIatIndices {};
std::atomic<size_t> FastLeafIatIndexCount {0};
std::array<std::atomic<uint64_t>, 16> FastLeafIatPageBloom {};
std::atomic<size_t> FastLeafIatEntryCount {0};
// 1024-bit page bloom filter covering EVERY code/FFS/hop/IAT page of all live FastLeafEntries, plus
// an exact count of currently inactive-but-revocable entries. Both are mutated and read exclusively
// under ThreadCreationMutex so VirtualProtect / VirtualFree / FlushInstructionCache storms outside
// fast-leaf pages skip scanning FastLeafEntries in O(1).
std::array<uint64_t, 16> FastLeafAllPagesBloom {};
size_t InactiveRevocableFastLeafCount {0};
std::atomic<uint64_t> WineQpcArm64InfoPtr {0};
constexpr size_t MAX_FAST_QPC_TARGETS = 4;
std::array<std::atomic<uint64_t>, MAX_FAST_QPC_TARGETS> FastQPCNativeECAddrs {};
std::atomic<size_t> FastQPCNativeECAddrCount {0};
std::atomic<uint64_t> RevokedFastLeafMask {0};
static_assert(FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) < 64, "RevokedFastLeafMask is a uint64_t bitmask "
                                                                                              "over Arm64ECFastLeafKind");

size_t FastLeafBucketIndex(uint64_t NativeECAddr) {
  const uint64_t Mixed = (NativeECAddr >> 2) * 0x9E3779B97F4A7C15ULL;
  return static_cast<size_t>(Mixed >> (64 - 12));
}

uint32_t FastLeafIatBloomBit(uint64_t Page) {
  const uint64_t P = Page >> FEXCore::Utils::FEX_PAGE_SHIFT;
  return static_cast<uint32_t>((P ^ (P >> 10) ^ (P >> 20)) & 1023U);
}

void RecordFastLeafIatBloomLocked(const FastLeafEntry& Entry) {
  auto MarkAddr = [](uint64_t Addr) {
    if (Addr == 0) {
      return;
    }
    const PageInterval IV = PageIntervalFor(Addr, sizeof(uint64_t));
    for (uint64_t Page = IV.Start; Page < IV.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      const uint32_t Bit = FastLeafIatBloomBit(Page);
      FastLeafIatPageBloom[Bit >> 6].fetch_or(1ULL << (Bit & 63U), std::memory_order_release);
    }
  };
  MarkAddr(Entry.IcallCheckSlotAddr);
  for (uint8_t h = 0; h < Entry.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
    MarkAddr(Entry.IatSlotAddr[h]);
  }
}

bool EntryHasTrackedIat(const FastLeafEntry& Entry) {
  if (Entry.IcallCheckSlotAddr != 0) {
    return true;
  }
  for (uint8_t h = 0; h < Entry.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
    if (Entry.IatSlotAddr[h] != 0) {
      return true;
    }
  }
  return false;
}

bool IsEntryInactiveRevocableLocked(const FastLeafEntry& Entry) {
  return !Entry.Unmapped.load(std::memory_order_relaxed) && !Entry.Active.load(std::memory_order_relaxed) && Entry.FFSAddr != 0 &&
         Entry.CodeHashLen != 0 && !Entry.NativeRevoked.load(std::memory_order_relaxed);
}

void MarkFastLeafAllPages(std::array<uint64_t, 16>& Bloom, const FastLeafEntry& Entry) {
  auto MarkRange = [&Bloom](uint64_t Addr, uint64_t Len) {
    if (Addr == 0) {
      return;
    }
    const PageInterval IV = PageIntervalFor(Addr, Len ? Len : 1);
    if (IV.End == ~uint64_t {0}) {
      Bloom.fill(~uint64_t {0});
      return;
    }
    for (uint64_t Page = IV.Start; Page < IV.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      const uint32_t Bit = FastLeafIatBloomBit(Page);
      Bloom[Bit >> 6] |= (1ULL << (Bit & 63U));
    }
  };

  const uint32_t BodyLen = Entry.CodeHashLen ? Entry.CodeHashLen : 4U;
  MarkRange(Entry.FFSAddr, FastLeafFFSLength);
  if (Entry.HopCount == 0) {
    MarkRange(Entry.NativeECAddr, BodyLen);
    return;
  }

  const uint8_t ClampedHops =
    Entry.HopCount > FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS ? static_cast<uint8_t>(FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS) : Entry.HopCount;
  MarkRange(Entry.NativeECAddr, Entry.HopSiteBytes[0] ? Entry.HopSiteBytes[0] : 4U);
  for (uint8_t h = 0; h < ClampedHops; ++h) {
    MarkRange(Entry.IatSlotAddr[h], sizeof(uint64_t));
    if (h + 1 < ClampedHops) {
      MarkRange(Entry.HopTargetAddr[h], Entry.HopSiteBytes[h + 1] ? Entry.HopSiteBytes[h + 1] : 4U);
    }
  }
  MarkRange(Entry.IcallHelperAddr, 28);
  MarkRange(Entry.IcallCheckSlotAddr, sizeof(uint64_t));
  MarkRange(Entry.TargetFfsAddr, FastLeafFFSLength);
  const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
  MarkRange(ResolvedAddr, BodyLen);
}

void RebuildFastLeafAllPagesBloomLocked() {
  std::array<uint64_t, 16> NewBloom {};
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  for (size_t i = 0; i < Count; ++i) {
    const auto& Entry = FastLeafEntries[i];
    if (!Entry.Unmapped.load(std::memory_order_acquire)) {
      MarkFastLeafAllPages(NewBloom, Entry);
    }
  }
  FastLeafAllPagesBloom = NewBloom;
}

bool MayOverlapFastLeafAllPagesLocked(uint64_t Address, uint64_t Size) {
  if (Size == 0) {
    return false;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  if (Range.End <= Range.Start) {
    return false;
  }
  if (Range.End == ~uint64_t {0} || (Range.End - Range.Start) > 64ULL * FEXCore::Utils::FEX_PAGE_SIZE) {
    return true;
  }
  for (uint64_t Page = Range.Start; Page < Range.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
    const uint32_t Bit = FastLeafIatBloomBit(Page);
    if ((FastLeafAllPagesBloom[Bit >> 6] & (1ULL << (Bit & 63U))) != 0) {
      return true;
    }
  }
  return false;
}

void PublishFastLeafEntryLocked(size_t Idx) {
  auto& Slot = FastLeafEntries[Idx];
  const size_t Bucket = FastLeafBucketIndex(Slot.NativeECAddr);
  Slot.NextInBucket = FastLeafBucketHead[Bucket].load(std::memory_order_relaxed);
  Slot.NativeRevoked.store(false, std::memory_order_relaxed);
  Slot.Unmapped.store(false, std::memory_order_relaxed);
  Slot.Active.store(true, std::memory_order_release);
  MarkFastLeafAllPages(FastLeafAllPagesBloom, Slot);
  if (EntryHasTrackedIat(Slot)) {
    RecordFastLeafIatBloomLocked(Slot);
    const size_t IatIdx = FastLeafIatIndexCount.load(std::memory_order_relaxed);
    if (IatIdx < FastLeafIatIndices.size()) {
      FastLeafIatIndices[IatIdx] = static_cast<uint16_t>(Idx);
      FastLeafIatIndexCount.store(IatIdx + 1, std::memory_order_release);
    }
    FastLeafIatEntryCount.fetch_add(1, std::memory_order_release);
  }
  FastLeafCount.store(Idx + 1, std::memory_order_release);
  FastLeafBucketHead[Bucket].store(static_cast<uint16_t>(Idx + 1), std::memory_order_release);
}

bool HasTrackedFastLeafIatOverlap(uint64_t Address, uint64_t Size) {
  if (FastLeafIatEntryCount.load(std::memory_order_acquire) == 0 || Size == 0) {
    return false;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  if (Range.End <= Range.Start) {
    return false;
  }
  if ((Range.End - Range.Start) <= 64ULL * FEXCore::Utils::FEX_PAGE_SIZE) {
    bool BloomHit = false;
    for (uint64_t Page = Range.Start; Page < Range.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      const uint32_t Bit = FastLeafIatBloomBit(Page);
      if ((FastLeafIatPageBloom[Bit >> 6].load(std::memory_order_acquire) & (1ULL << (Bit & 63U))) != 0) {
        BloomHit = true;
        break;
      }
    }
    if (!BloomHit) {
      return false;
    }
  }
  const size_t IatCount = FastLeafIatIndexCount.load(std::memory_order_acquire);
  for (size_t k = 0; k < IatCount; ++k) {
    const auto& Entry = FastLeafEntries[FastLeafIatIndices[k]];
    if (Entry.Unmapped.load(std::memory_order_acquire) || Entry.HopCount == 0) {
      continue;
    }
    if (Entry.IcallCheckSlotAddr != 0 && IntervalsOverlap(PageIntervalFor(Entry.IcallCheckSlotAddr, sizeof(uint64_t)), Range)) {
      return true;
    }
    for (uint8_t h = 0; h < Entry.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
      if (Entry.IatSlotAddr[h] != 0 && IntervalsOverlap(PageIntervalFor(Entry.IatSlotAddr[h], sizeof(uint64_t)), Range)) {
        return true;
      }
    }
  }
  return false;
}

struct FusedTrackedPage {
  uint64_t Page {};
  uint64_t AllocBase {};
  uint32_t ExpectedProt {};
};
constexpr size_t MAX_FUSED_TRACKED_PAGES = 4096;

uint32_t FusedPageBloomBit(uint64_t Page) {
  const uint64_t H = (Page >> 12) ^ (Page >> 20);
  return static_cast<uint32_t>(H & 255U);
}

// Fixed-size O(1) open-addressing page table guarded by ThreadCreationMutex.
struct FusedTrackedPageTable {
  static constexpr size_t HASH_BUCKETS = MAX_FUSED_TRACKED_PAGES * 2;
  static_assert((HASH_BUCKETS & (HASH_BUCKETS - 1)) == 0);

  std::array<FusedTrackedPage, MAX_FUSED_TRACKED_PAGES> Entries {};
  std::array<uint16_t, HASH_BUCKETS> Index {}; // Entry index + 1 (0 = empty)
  size_t Count {0};

  static size_t HashPage(uint64_t Page) {
    const uint64_t P = Page >> FEXCore::Utils::FEX_PAGE_SHIFT;
    return static_cast<size_t>((P ^ (P >> 13) ^ (P >> 26)) & (HASH_BUCKETS - 1));
  }

  size_t Find(uint64_t Page) const {
    if (Count == 0) {
      return MAX_FUSED_TRACKED_PAGES;
    }
    size_t Slot = HashPage(Page);
    while (const uint16_t Encoded = Index[Slot]) {
      const size_t EntryIdx = static_cast<size_t>(Encoded - 1);
      if (Entries[EntryIdx].Page == Page) {
        return EntryIdx;
      }
      Slot = (Slot + 1) & (HASH_BUCKETS - 1);
    }
    return MAX_FUSED_TRACKED_PAGES;
  }

  void Insert(const FusedTrackedPage& Entry) {
    const size_t EntryIdx = Count++;
    Entries[EntryIdx] = Entry;
    size_t Slot = HashPage(Entry.Page);
    while (Index[Slot] != 0) {
      Slot = (Slot + 1) & (HASH_BUCKETS - 1);
    }
    Index[Slot] = static_cast<uint16_t>(EntryIdx + 1);
  }

  bool HasOverlapMismatch(PageInterval Range, uint32_t NewProt) const {
    if (Count == 0 || Range.End <= Range.Start) {
      return false;
    }
    if ((Range.End - Range.Start) <= 64ULL * FEXCore::Utils::FEX_PAGE_SIZE) {
      for (uint64_t Page = Range.Start; Page < Range.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
        const size_t Idx = Find(Page);
        if (Idx != MAX_FUSED_TRACKED_PAGES && (NewProt == 0 || NewProt != Entries[Idx].ExpectedProt)) {
          return true;
        }
      }
      return false;
    }
    for (size_t i = 0; i < Count; ++i) {
      const auto& Entry = Entries[i];
      if (IntervalsOverlap({Entry.Page, Entry.Page + FEXCore::Utils::FEX_PAGE_SIZE}, Range) && (NewProt == 0 || NewProt != Entry.ExpectedProt)) {
        return true;
      }
    }
    return false;
  }

  void Prune(PageInterval Range, std::array<uint64_t, 4>& OutNonExecBloom, size_t& OutNonExecCount) {
    OutNonExecBloom = {};
    OutNonExecCount = 0;
    if (Count == 0) {
      return;
    }
    size_t WriteIdx = 0;
    for (size_t i = 0; i < Count; ++i) {
      const auto& Entry = Entries[i];
      const bool PageHit = IntervalsOverlap({Entry.Page, Entry.Page + FEXCore::Utils::FEX_PAGE_SIZE}, Range);
      const bool BaseHit = Entry.AllocBase >= Range.Start && Entry.AllocBase < Range.End;
      if (!PageHit && !BaseHit) {
        Entries[WriteIdx++] = Entry;
        if (Entry.ExpectedProt != PAGE_EXECUTE_READ) {
          const uint32_t Bit = FusedPageBloomBit(Entry.Page);
          OutNonExecBloom[Bit >> 6] |= (1ULL << (Bit & 63U));
          ++OutNonExecCount;
        }
      }
    }
    if (WriteIdx == Count) {
      return;
    }
    Count = WriteIdx;
    Index.fill(0);
    for (size_t i = 0; i < Count; ++i) {
      size_t Slot = HashPage(Entries[i].Page);
      while (Index[Slot] != 0) {
        Slot = (Slot + 1) & (HASH_BUCKETS - 1);
      }
      Index[Slot] = static_cast<uint16_t>(i + 1);
    }
  }
};

FusedTrackedPageTable FusedTrackedPages {}; // Guarded by ThreadCreationMutex
std::atomic<bool> FusedEntryGloballyRevoked {false};
// Lock-free pre-filter for non-executable fused GOT pages (`.rdata` / `.data`) so
// NotifyMemoryProtect / FlushInstructionCache fast paths catch protection changes on
// non-executable GOT slots without taking ThreadCreationMutex on unrelated heap/stack ranges.
std::array<std::atomic<uint64_t>, 4> FusedNonExecPageBloom {};
std::atomic<size_t> FusedNonExecPageCount {0};

// Independent tracking table and revocation state for zero-FPCR, zero-QSave NoFP fused leaf
// bridges (`ExitFunctionECFusedNoFP_*`). Revoking a NoFP body/hop/IAT/sub-target page degrades
// NoFP entries cleanly to their regular `ExitFunctionECFused_<BaseKind>` bridges without
// revoking standard fused entry thunks globally.
FusedTrackedPageTable FusedNoFPTrackedPages {}; // Guarded by ThreadCreationMutex
std::atomic<bool> FusedNoFPEntryGloballyRevoked {false};
std::array<std::atomic<uint64_t>, 4> FusedNoFPNonExecPageBloom {};
std::atomic<size_t> FusedNoFPNonExecPageCount {0};
// Monotonic counter bumped on memory protection, unmap, free, or icache flush mutations so
// lock-free NoFP verification fails closed if any RX -> RWX -> RX modification raced with it.
std::atomic<uint64_t> NoFPMemoryMutationEpoch {1};

void BumpNoFPMemoryMutationEpoch() {
  NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
}

bool MayOverlapFusedNonExecPages(uint64_t Address, uint64_t Size) {
  const bool CheckBase =
    !FusedEntryGloballyRevoked.load(std::memory_order_acquire) && FusedNonExecPageCount.load(std::memory_order_acquire) != 0;
  const bool CheckNoFP =
    !FusedNoFPEntryGloballyRevoked.load(std::memory_order_acquire) && FusedNoFPNonExecPageCount.load(std::memory_order_acquire) != 0;
  if ((!CheckBase && !CheckNoFP) || Size == 0) {
    return false;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  if (Range.End <= Range.Start) {
    return false;
  }
  if ((Range.End - Range.Start) > 64ULL * FEXCore::Utils::FEX_PAGE_SIZE) {
    return true;
  }
  for (uint64_t Page = Range.Start; Page < Range.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
    const uint32_t Bit = FusedPageBloomBit(Page);
    const uint64_t Mask = 1ULL << (Bit & 63U);
    if (CheckBase && (FusedNonExecPageBloom[Bit >> 6].load(std::memory_order_acquire) & Mask) != 0) {
      return true;
    }
    if (CheckNoFP && (FusedNoFPNonExecPageBloom[Bit >> 6].load(std::memory_order_acquire) & Mask) != 0) {
      return true;
    }
  }
  return false;
}

struct ChpeImageMetaCacheEntry {
  uint64_t ImageBase {};
  uint32_t DispatchRetRva {};
  uint32_t DispatchICallRva {};
  uint32_t DispatchICallCfgRva {};
  bool Valid {false};
  bool HasRet {false};
  bool HasICall {false};
};
constexpr size_t CHPE_META_CACHE_SIZE = 128;
static_assert((CHPE_META_CACHE_SIZE & (CHPE_META_CACHE_SIZE - 1)) == 0);
// Strict leaf lock: never acquire any other lock or perform fault-safe guest reads while held.
FEX::Windows::SharedMutex ChpeMetaCacheLock;
std::array<ChpeImageMetaCacheEntry, CHPE_META_CACHE_SIZE> ChpeMetaCache {};
std::atomic<uint64_t> ChpeMetaCacheEpoch {1};

size_t ChpeMetaCacheSlot(uint64_t ImageBase) {
  const uint64_t Mixed = (ImageBase >> 16) * 0x9E3779B97F4A7C15ULL;
  return static_cast<size_t>(Mixed >> (64 - 7));
}

void InvalidateChpeMetaCache(uint64_t Start, uint64_t Size) {
  std::unique_lock Lock(ChpeMetaCacheLock);
  ChpeMetaCacheEpoch.fetch_add(1, std::memory_order_acq_rel);
  if (Size == 0) {
    for (auto& Entry : ChpeMetaCache) {
      Entry.Valid = false;
    }
    return;
  }
  const PageInterval Range = PageIntervalFor(Start, Size);
  for (auto& Entry : ChpeMetaCache) {
    if (Entry.Valid && Entry.ImageBase >= Range.Start && Entry.ImageBase < Range.End) {
      Entry.Valid = false;
    }
  }
}

ChpeImageMetaCacheEntry LookupOrPopulateChpeImageMeta(uint64_t ImageBase) {
  const size_t SlotIdx = ChpeMetaCacheSlot(ImageBase);
  {
    std::shared_lock Lock(ChpeMetaCacheLock);
    const auto& Cached = ChpeMetaCache[SlotIdx];
    if (Cached.Valid && Cached.ImageBase == ImageBase) {
      return Cached;
    }
  }

  const uint64_t StartEpoch = ChpeMetaCacheEpoch.load(std::memory_order_acquire);
  const auto ReadGuest = [](uint64_t Addr, void* Dst, size_t Len) -> bool {
    return Addr != 0 && Addr < (1ULL << 47) && Len <= (1ULL << 47) - Addr &&
           FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst, reinterpret_cast<const void*>(Addr), Len) == Len;
  };
  ChpeImageMetaCacheEntry Entry {};
  Entry.ImageBase = ImageBase;
  Entry.Valid = true;
  Entry.HasRet = FEXCore::ParsePeImageChpeDispatchRetRva(ImageBase, ReadGuest, Entry.DispatchRetRva);
  Entry.HasICall = FEXCore::ParsePeImageChpeDispatchICallRvas(ImageBase, ReadGuest, Entry.DispatchICallRva, Entry.DispatchICallCfgRva);

  {
    std::unique_lock Lock(ChpeMetaCacheLock);
    if (ChpeMetaCacheEpoch.load(std::memory_order_acquire) == StartEpoch) {
      ChpeMetaCache[SlotIdx] = Entry;
    }
  }
  return Entry;
}

// Verifies via cached PE32+ CHPE metadata (populated with fault-safe guest reads) that `SlotAddr`
// is the `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_ret` slot of the image at `ImageBase`.
bool IsImageChpeDispatchRetSlot(uint64_t ImageBase, uint64_t SlotAddr) {
  if (!ImageBase || SlotAddr < ImageBase || (SlotAddr & 7ULL) != 0) {
    return false;
  }
  const auto Meta = LookupOrPopulateChpeImageMeta(ImageBase);
  return Meta.HasRet && ImageBase + Meta.DispatchRetRva == SlotAddr;
}

// Verifies via cached PE32+ CHPE metadata (populated with fault-safe guest reads) that `SlotAddr`
// is the `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_icall` or `__os_arm64x_dispatch_icall_cfg`
// slot of the image at `ImageBase`.
bool IsImageChpeDispatchICallSlot(uint64_t ImageBase, uint64_t SlotAddr) {
  if (!ImageBase || SlotAddr < ImageBase || (SlotAddr & 7ULL) != 0) {
    return false;
  }
  const auto Meta = LookupOrPopulateChpeImageMeta(ImageBase);
  if (!Meta.HasICall) {
    return false;
  }
  return (Meta.DispatchICallRva != 0 && ImageBase + Meta.DispatchICallRva == SlotAddr) ||
         (Meta.DispatchICallCfgRva != 0 && ImageBase + Meta.DispatchICallCfgRva == SlotAddr);
}

// Reads ntdll's LIVE `__os_arm64x_dispatch_icall` / `__os_arm64x_dispatch_icall_cfg` pointers.
// Must be read dynamically (never cached during ProcessInit) because Wine updates ntdll's slot
// from `arm64x_check_icall_early` to `arm64x_check_call` immediately after `pProcessInit()`.
void GetLiveNtDllDispatchICall(uint64_t& OutDispatchICall, uint64_t& OutDispatchICallCfg) {
  OutDispatchICall = 0;
  OutDispatchICallCfg = 0;
  if (!NtDllBase) {
    return;
  }
  const auto ReadSlot = [](uint32_t Rva) -> uint64_t {
    if (!Rva || (Rva & 7U) != 0) {
      return 0;
    }
    uint64_t Val {};
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Val, reinterpret_cast<const void*>(NtDllBase + Rva), sizeof(Val)) != sizeof(Val)) {
      return 0;
    }
    return (Val != 0 && Val < (1ULL << 47)) ? Val : 0;
  };
  OutDispatchICall = ReadSlot(NtDllChpeDispatchICallRva.load(std::memory_order_acquire));
  OutDispatchICallCfg = ReadSlot(NtDllChpeDispatchICallCfgRva.load(std::memory_order_acquire));
}

bool IsValidIcallCheckSlot(uintptr_t HelperAllocBase, uint64_t CheckSlotAddr) {
  if (!HelperAllocBase || CheckSlotAddr == 0 || (CheckSlotAddr & 7ULL) != 0 || CheckSlotAddr >= (1ULL << 47)) {
    return false;
  }
  uint64_t LiveDispatchICall {};
  uint64_t LiveDispatchICallCfg {};
  GetLiveNtDllDispatchICall(LiveDispatchICall, LiveDispatchICallCfg);
  if (!LiveDispatchICall && !LiveDispatchICallCfg) {
    return false;
  }
  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(CheckSlotAddr), &Info, sizeof(Info)) || Info.State != MEM_COMMIT ||
      Info.Type != MEM_IMAGE || reinterpret_cast<uintptr_t>(Info.AllocationBase) != HelperAllocBase) {
    return false;
  }
  // Exact equality rejects PAGE_GUARD / PAGE_NOACCESS. Accept both .rdata (MSVC/llvm-mingw) and
  // .data (Wine libwinecrt0) since IsImageChpeDispatchICallSlot authenticates the PE CHPE metadata
  // RVA and the live pointer value must match ntdll's active __os_arm64x_dispatch_icall(_cfg).
  const bool AllowedProt =
    (Info.Protect == PAGE_READONLY || Info.Protect == PAGE_EXECUTE_READ || Info.Protect == PAGE_READWRITE || Info.Protect == PAGE_WRITECOPY);
  if (!AllowedProt) {
    return false;
  }
  const uintptr_t RegionEnd = reinterpret_cast<uintptr_t>(Info.BaseAddress) + Info.RegionSize;
  if (RegionEnd <= CheckSlotAddr || (RegionEnd - CheckSlotAddr) < sizeof(uint64_t)) {
    return false;
  }
  if (!IsImageChpeDispatchICallSlot(static_cast<uint64_t>(HelperAllocBase), CheckSlotAddr)) {
    return false;
  }
  uint64_t SlotVal {};
  if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&SlotVal, reinterpret_cast<const void*>(CheckSlotAddr), sizeof(SlotVal)) != sizeof(SlotVal)) {
    return false;
  }
  return (LiveDispatchICall != 0 && SlotVal == LiveDispatchICall) || (LiveDispatchICallCfg != 0 && SlotVal == LiveDispatchICallCfg);
}

void ApplyFusedEntryPointersToThread(FEXCore::Core::InternalThreadState* Thread) {
  if (!Thread) {
    return;
  }
  const std::array<void*, FEXCore::ARM64EC_FUSED_ENTRY_COUNT> FusedStubs = {
    &ExitFunctionECFused_Void4,
    &ExitFunctionECFused_Int4,
    &ExitFunctionECFused_Void5,
    &ExitFunctionECFused_Int5,
    &ExitFunctionECFused_Void6,
    &ExitFunctionECFused_Int6,
    &ExitFunctionECFused_Void7,
    &ExitFunctionECFused_Int7,
    &ExitFunctionECFused_Void8,
    &ExitFunctionECFused_Int8,
    &ExitFunctionECFused_VoidFmovS0S1,
    &ExitFunctionECFused_IntFmovS0S1,
    &ExitFunctionECFused_VoidFmovS0S1_S1S2,
    &ExitFunctionECFused_IntFmovS0S1_S1S2,
    &ExitFunctionECFused_VoidFmovS0S1_S1S2_S2S3,
    &ExitFunctionECFused_IntFmovS0S1_S1S2_S2S3,
    &ExitFunctionECFused_VoidFmovS0S2,
    &ExitFunctionECFused_IntFmovS0S2,
    &ExitFunctionECFused_VoidFmovS0S2_S1S3,
    &ExitFunctionECFused_IntFmovS0S2_S1S3,
    &ExitFunctionECFused_VoidFmovS0S3,
    &ExitFunctionECFused_IntFmovS0S3,
    &ExitFunctionECFused_VoidFmovD0D1,
    &ExitFunctionECFused_IntFmovD0D1,
    &ExitFunctionECFused_VoidFmovD0D1_D1D2,
    &ExitFunctionECFused_VoidFmovD0D2,
    &ExitFunctionECFused_Sret0,
    &ExitFunctionECFused_Sret1,
    &ExitFunctionECFused_Sret2,
    &ExitFunctionECFused_Sret3,
    &ExitFunctionECFusedNoFP_Void4,
    &ExitFunctionECFusedNoFP_Int4,
    &ExitFunctionECFusedNoFP_Void5,
    &ExitFunctionECFusedNoFP_Int5,
    &ExitFunctionECFusedNoFP_Void6,
    &ExitFunctionECFusedNoFP_Int6,
    &ExitFunctionECFusedNoFP_Void7,
    &ExitFunctionECFusedNoFP_Int7,
    &ExitFunctionECFusedNoFP_Void8,
    &ExitFunctionECFusedNoFP_Int8,
    &ExitFunctionECFusedNoFP_Sret0,
    &ExitFunctionECFusedNoFP_Sret1,
    &ExitFunctionECFusedNoFP_Sret2,
    &ExitFunctionECFusedNoFP_Sret3,
    &ExitFunctionECFusedNoFPCR_Void4,
    &ExitFunctionECFusedNoFPCR_Int4,
    &ExitFunctionECFusedNoFPCR_Void5,
    &ExitFunctionECFusedNoFPCR_Int5,
    &ExitFunctionECFusedNoFPCR_Void6,
    &ExitFunctionECFusedNoFPCR_Int6,
    &ExitFunctionECFusedNoFPCR_Void7,
    &ExitFunctionECFusedNoFPCR_Int7,
    &ExitFunctionECFusedNoFPCR_Void8,
    &ExitFunctionECFusedNoFPCR_Int8,
    &ExitFunctionECFusedNoFPCR_Sret0,
    &ExitFunctionECFusedNoFPCR_Sret1,
    &ExitFunctionECFusedNoFPCR_Sret2,
    &ExitFunctionECFusedNoFPCR_Sret3,
  };
  static_assert(static_cast<size_t>(FEXCore::Arm64ECStandardEntryThunkKind::Void4) == 1);
  static_assert(static_cast<size_t>(FEXCore::Arm64ECStandardEntryThunkKind::NoFPCRSret3) == FEXCore::ARM64EC_FUSED_ENTRY_COUNT);

  const bool BaseEnabled = RetToEntryFastReturnEnabled != 0 && !FusedEntryGloballyRevoked.load(std::memory_order_acquire);
  const bool NoFPEnabled = BaseEnabled && !FusedNoFPEntryGloballyRevoked.load(std::memory_order_acquire);
  const uintptr_t Fallback = reinterpret_cast<uintptr_t>(&ExitFunctionEC);
  for (size_t i = 0; i < FEXCore::ARM64EC_FUSED_ENTRY_COUNT; ++i) {
    const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(i + 1);
    if (!BaseEnabled) {
      Thread->ExitFunctionECFused[i] = Fallback;
    } else if (FEXCore::IsZeroFPCRFusedEntryKind(Kind) && !NoFPEnabled) {
      const size_t BaseIdx = static_cast<size_t>(FEXCore::BaseFusedEntryKind(Kind)) - 1;
      Thread->ExitFunctionECFused[i] = reinterpret_cast<uintptr_t>(FusedStubs[BaseIdx]);
    } else {
      Thread->ExitFunctionECFused[i] = reinterpret_cast<uintptr_t>(FusedStubs[i]);
    }
  }
}

bool IsPageExecuteRead(uintptr_t Addr, size_t* AvailRegionBytes = nullptr);

bool TryTrackFusedEntryPagesLocked(uint64_t AllocBase, uint64_t NativeECAddr, uint64_t EntryThunk, uint32_t VerifiedBytes,
                                   uint64_t GotSlotAddress, uint32_t GotProt) {
  if (RetToEntryFastReturnEnabled == 0 || FusedEntryGloballyRevoked.load(std::memory_order_acquire)) {
    return false;
  }

  std::array<FusedTrackedPage, 8> Needed {};
  size_t NeededCount = 0;
  auto AddRange = [&](uint64_t Addr, uint64_t Len, uint32_t ExpectedProt) -> bool {
    const PageInterval IV = PageIntervalFor(Addr, Len);
    for (uint64_t Page = IV.Start; Page < IV.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      bool Seen = false;
      for (size_t i = 0; i < NeededCount; ++i) {
        if (Needed[i].Page == Page) {
          if (Needed[i].ExpectedProt != ExpectedProt) {
            return false;
          }
          Seen = true;
          break;
        }
      }
      if (!Seen) {
        if (NeededCount >= Needed.size()) {
          return false;
        }
        Needed[NeededCount++] = {Page, AllocBase, ExpectedProt};
      }
    }
    return true;
  };

  if (!AddRange(NativeECAddr - 4, 4, PAGE_EXECUTE_READ) || !AddRange(EntryThunk, VerifiedBytes, PAGE_EXECUTE_READ) ||
      !AddRange(GotSlotAddress, sizeof(uint64_t), GotProt)) {
    return false;
  }

  std::array<FusedTrackedPage, 8> ToInsert {};
  size_t InsertCount = 0;
  std::array<size_t, 8> ToPromote {};
  size_t PromoteCount = 0;
  for (size_t i = 0; i < NeededCount; ++i) {
    const size_t ExistingIdx = FusedTrackedPages.Find(Needed[i].Page);
    if (ExistingIdx != MAX_FUSED_TRACKED_PAGES) {
      if (FusedTrackedPages.Entries[ExistingIdx].ExpectedProt != Needed[i].ExpectedProt) {
        if (FusedTrackedPages.Entries[ExistingIdx].ExpectedProt == PAGE_WRITECOPY && Needed[i].ExpectedProt == PAGE_READWRITE) {
          ToPromote[PromoteCount++] = ExistingIdx;
        } else {
          return false;
        }
      }
    } else {
      ToInsert[InsertCount++] = Needed[i];
    }
  }

  if (FusedTrackedPages.Count + InsertCount > MAX_FUSED_TRACKED_PAGES) {
    return false;
  }

  // Re-verify newly tracked pages under ThreadCreationMutex so a VirtualProtect that completed
  // before we acquired the lock (while these pages were not yet in FusedTrackedPages) cannot slip by.
  if (InsertCount > 0) {
    size_t ThunkAvailBytes = 0;
    MEMORY_BASIC_INFORMATION GotInfo {};
    uint64_t GotTarget {};
    if (!IsPageExecuteRead(NativeECAddr - 4) || !IsPageExecuteRead(EntryThunk, &ThunkAvailBytes) || ThunkAvailBytes < VerifiedBytes ||
        !::VirtualQuery(reinterpret_cast<LPCVOID>(GotSlotAddress), &GotInfo, sizeof(GotInfo)) || GotInfo.State != MEM_COMMIT ||
        GotInfo.Type != MEM_IMAGE || reinterpret_cast<uint64_t>(GotInfo.AllocationBase) != AllocBase || GotInfo.Protect != GotProt ||
        FEXCore::FaultSafeGuestRead::CopyGuestBytes(&GotTarget, reinterpret_cast<const void*>(GotSlotAddress), sizeof(GotTarget)) != sizeof(GotTarget) ||
        GotTarget != reinterpret_cast<uint64_t>(&RetToEntryThunk)) {
      return false;
    }
  }

  for (size_t i = 0; i < PromoteCount; ++i) {
    auto& Entry = FusedTrackedPages.Entries[ToPromote[i]];
    const bool WasExec = (Entry.ExpectedProt == PAGE_EXECUTE_READ);
    Entry.ExpectedProt = PAGE_READWRITE;
    if (WasExec) {
      const uint32_t Bit = FusedPageBloomBit(Entry.Page);
      FusedNonExecPageBloom[Bit >> 6].fetch_or(1ULL << (Bit & 63U), std::memory_order_release);
      FusedNonExecPageCount.fetch_add(1, std::memory_order_release);
    }
  }
  for (size_t i = 0; i < InsertCount; ++i) {
    FusedTrackedPages.Insert(ToInsert[i]);
    if (ToInsert[i].ExpectedProt != PAGE_EXECUTE_READ) {
      const uint32_t Bit = FusedPageBloomBit(ToInsert[i].Page);
      FusedNonExecPageBloom[Bit >> 6].fetch_or(1ULL << (Bit & 63U), std::memory_order_release);
      FusedNonExecPageCount.fetch_add(1, std::memory_order_release);
    }
  }
  return true;
}

void RevokeFusedEntriesInRangeLocked(uint64_t Address, uint64_t Size, uint32_t NewProt) {
  if (FusedEntryGloballyRevoked.load(std::memory_order_acquire) || FusedTrackedPages.Count == 0 || Size == 0) {
    return;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  if (FusedTrackedPages.HasOverlapMismatch(Range, NewProt)) {
    FusedEntryGloballyRevoked.store(true, std::memory_order_release);
    for (auto& [TID, Thread] : Threads) {
      ApplyFusedEntryPointersToThread(Thread);
    }
    if (InvalidationTracker) {
      InvalidationTracker->InvalidateAlignedInterval(Address, Size, false);
    }
    LogMan::Msg::IFmt("FEX: Revoked ARM64EC fused entry stubs (range {:X}..{:X}, prot {:X})", Range.Start, Range.End, NewProt);
  }
}

void RevokeFusedNoFPEntriesInRangeLocked(uint64_t Address, uint64_t Size, uint32_t NewProt) {
  if (FusedNoFPEntryGloballyRevoked.load(std::memory_order_acquire) || FusedNoFPTrackedPages.Count == 0 || Size == 0) {
    return;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  if (FusedNoFPTrackedPages.HasOverlapMismatch(Range, NewProt)) {
    FusedNoFPEntryGloballyRevoked.store(true, std::memory_order_release);
    for (auto& [TID, Thread] : Threads) {
      ApplyFusedEntryPointersToThread(Thread);
    }
    if (InvalidationTracker) {
      InvalidationTracker->InvalidateAlignedInterval(Address, Size, false);
    }
    LogMan::Msg::IFmt("FEX: Revoked ARM64EC NoFP fused leaf bridges (range {:X}..{:X}, prot {:X})", Range.Start, Range.End, NewProt);
  }
}

void PruneUnmappedArm64ECStateLocked(uint64_t Address, uint64_t Size) {
  if (Size == 0) {
    return;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  InvalidateChpeMetaCache(Range.End == ~uint64_t {0} ? 0 : Range.Start, Range.End == ~uint64_t {0} ? 0 : (Range.End - Range.Start));

  std::array<uint64_t, 4> NewNonExecBloom {};
  size_t NewNonExecCount = 0;
  FusedTrackedPages.Prune(Range, NewNonExecBloom, NewNonExecCount);
  for (size_t k = 0; k < FusedNonExecPageBloom.size(); ++k) {
    FusedNonExecPageBloom[k].store(NewNonExecBloom[k], std::memory_order_release);
  }
  FusedNonExecPageCount.store(NewNonExecCount, std::memory_order_release);

  std::array<uint64_t, 4> NewNoFPNonExecBloom {};
  size_t NewNoFPNonExecCount = 0;
  FusedNoFPTrackedPages.Prune(Range, NewNoFPNonExecBloom, NewNoFPNonExecCount);
  for (size_t k = 0; k < FusedNoFPNonExecPageBloom.size(); ++k) {
    FusedNoFPNonExecPageBloom[k].store(NewNoFPNonExecBloom[k], std::memory_order_release);
  }
  FusedNoFPNonExecPageCount.store(NewNoFPNonExecCount, std::memory_order_release);
  NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);

  const size_t LeafCount = FastLeafCount.load(std::memory_order_acquire);
  if (LeafCount == 0 || !MayOverlapFastLeafAllPagesLocked(Address, Size)) {
    return;
  }

  bool AnyLeafUnmapped = false;
  bool AnyIatUnmapped = false;
  bool NeedFullCodeDrop = false;
  for (size_t i = 0; i < LeafCount; ++i) {
    auto& Entry = FastLeafEntries[i];
    if (Entry.Unmapped.load(std::memory_order_acquire)) {
      continue;
    }
    const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
    const auto Match =
      FEXCore::MatchArm64ECFastLeafRanges(Entry.FFSAddr, Entry.NativeECAddr, ResolvedAddr, Entry.CodeHashLen ? Entry.CodeHashLen : 4U,
                                          Entry.HopCount, Entry.HopTargetAddr, Entry.IatSlotAddr, Entry.HopSiteBytes, Address, Size,
                                          FEXCore::Utils::FEX_PAGE_SIZE, Entry.TargetFfsAddr, Entry.IcallHelperAddr, Entry.IcallCheckSlotAddr);
    if (Match.AnyHit()) {
      const bool WasInactiveRevocable = IsEntryInactiveRevocableLocked(Entry);
      const bool HadIat = EntryHasTrackedIat(Entry);
      Entry.Active.store(false, std::memory_order_release);
      Entry.CodeHashLen = 0;
      Entry.Unmapped.store(true, std::memory_order_release);
      AnyLeafUnmapped = true;
      if (WasInactiveRevocable && InactiveRevocableFastLeafCount > 0) {
        --InactiveRevocableFastLeafCount;
      }
      if (HadIat) {
        FastLeafIatEntryCount.fetch_sub(1, std::memory_order_release);
        AnyIatUnmapped = true;
      }
      if (Entry.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastQPC) {
        const size_t QpcCount = FastQPCNativeECAddrCount.load(std::memory_order_acquire);
        for (size_t q = 0; q < QpcCount; ++q) {
          if (FastQPCNativeECAddrs[q].load(std::memory_order_acquire) == Entry.NativeECAddr) {
            FastQPCNativeECAddrs[q].store(0, std::memory_order_release);
          }
        }
      }
      // If a cross-DLL target/IAT unmapped while the wrapper DLL remained mapped, or an inline
      // TEB/TLS fast leaf entry was unmapped, drop JIT code so surviving callers recompile cleanly.
      if ((Entry.HopCount > 0 && !Match.WrapperHit) || FEXCore::HLE::IsArm64ECInlineTEBLeafKind(Entry.Kind)) {
        NeedFullCodeDrop = true;
      }
    }
  }
  if (AnyLeafUnmapped) {
    RebuildFastLeafAllPagesBloomLocked();
  }
  if (AnyIatUnmapped) {
    std::array<uint64_t, 16> NewIatBloom {};
    auto MarkBloom = [&NewIatBloom](uint64_t Addr) {
      if (Addr == 0) {
        return;
      }
      const PageInterval IV = PageIntervalFor(Addr, sizeof(uint64_t));
      for (uint64_t Page = IV.Start; Page < IV.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
        const uint32_t Bit = FastLeafIatBloomBit(Page);
        NewIatBloom[Bit >> 6] |= (1ULL << (Bit & 63U));
      }
    };
    const size_t IatCount = FastLeafIatIndexCount.load(std::memory_order_acquire);
    for (size_t k = 0; k < IatCount; ++k) {
      const auto& Entry = FastLeafEntries[FastLeafIatIndices[k]];
      if (Entry.Unmapped.load(std::memory_order_acquire)) {
        continue;
      }
      MarkBloom(Entry.IcallCheckSlotAddr);
      for (uint8_t h = 0; h < Entry.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
        MarkBloom(Entry.IatSlotAddr[h]);
      }
    }
    for (size_t k = 0; k < FastLeafIatPageBloom.size(); ++k) {
      FastLeafIatPageBloom[k].store(NewIatBloom[k], std::memory_order_release);
    }
  }
  if (NeedFullCodeDrop && InvalidationTracker) {
    InvalidationTracker->InvalidateAlignedInterval(0, 0, false);
  }
}

uint64_t MatchFastQPCNativeECAddr(uint64_t RestoredGuestRIP) {
  const size_t Count = FastQPCNativeECAddrCount.load(std::memory_order_acquire);
  for (size_t i = 0; i < Count; ++i) {
    const uint64_t Addr = FastQPCNativeECAddrs[i].load(std::memory_order_acquire);
    if (Addr != 0 && Addr == RestoredGuestRIP) {
      return Addr;
    }
  }
  return 0;
}

bool IsPageExecuteRead(uintptr_t Addr, size_t* AvailRegionBytes) {
  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Addr), &Info, sizeof(Info))) {
    return false;
  }
  // The whole value: PAGE_EXECUTE_READ | PAGE_GUARD (guard-page hooks) must not pass, reading it would
  // consume the guard inside FEX.
  if (Info.State != MEM_COMMIT || Info.Protect != PAGE_EXECUTE_READ) {
    return false;
  }
  if (AvailRegionBytes) {
    const uintptr_t RegionEnd = reinterpret_cast<uintptr_t>(Info.BaseAddress) + Info.RegionSize;
    *AvailRegionBytes = RegionEnd > Addr ? (RegionEnd - Addr) : 0;
  }
  return true;
}

bool IsImagePageExecuteRead(uintptr_t Addr, size_t* AvailRegionBytes = nullptr, uintptr_t* AllocBase = nullptr) {
  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Addr), &Info, sizeof(Info))) {
    return false;
  }
  if (Info.State != MEM_COMMIT || Info.Type != MEM_IMAGE || Info.Protect != PAGE_EXECUTE_READ || !Info.AllocationBase) {
    return false;
  }
  if (AvailRegionBytes) {
    const uintptr_t RegionEnd = reinterpret_cast<uintptr_t>(Info.BaseAddress) + Info.RegionSize;
    *AvailRegionBytes = RegionEnd > Addr ? (RegionEnd - Addr) : 0;
  }
  if (AllocBase) {
    *AllocBase = reinterpret_cast<uintptr_t>(Info.AllocationBase);
  }
  return true;
}

bool IsImagePageReadOnly(uintptr_t Addr, size_t* AvailRegionBytes = nullptr, uintptr_t* AllocBase = nullptr) {
  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Addr), &Info, sizeof(Info))) {
    return false;
  }
  if (Info.State != MEM_COMMIT || Info.Type != MEM_IMAGE || Info.Protect != PAGE_READONLY || !Info.AllocationBase) {
    return false;
  }
  if (AvailRegionBytes) {
    const uintptr_t RegionEnd = reinterpret_cast<uintptr_t>(Info.BaseAddress) + Info.RegionSize;
    *AvailRegionBytes = RegionEnd > Addr ? (RegionEnd - Addr) : 0;
  }
  if (AllocBase) {
    *AllocBase = reinterpret_cast<uintptr_t>(Info.AllocationBase);
  }
  return true;
}
// Stack-local VirtualQuery cache used within a single lock-free leaf/hop verification pass
// to avoid issuing 4-8 duplicate NtQueryVirtualMemory syscalls for addresses in the same
// image section. Mutations are still caught by re-verification under ThreadCreationMutex.
struct ImageRegionQueryCache {
  struct CachedRegion {
    uintptr_t Base {};
    uintptr_t End {};
    uintptr_t AllocBase {};
    DWORD Protect {};
  };

  std::array<CachedRegion, 6> Regions {};
  size_t Count {0};

  void Seed(const MEMORY_BASIC_INFORMATION& Info) {
    if (Info.State != MEM_COMMIT || Info.Type != MEM_IMAGE || !Info.AllocationBase || Info.RegionSize == 0) {
      return;
    }
    const uintptr_t Base = reinterpret_cast<uintptr_t>(Info.BaseAddress);
    const uintptr_t End = Base + Info.RegionSize;
    if (End <= Base) {
      return;
    }
    for (size_t i = 0; i < Count; ++i) {
      if (Regions[i].Base == Base && Regions[i].End == End) {
        return;
      }
    }
    if (Count < Regions.size()) {
      Regions[Count++] = {Base, End, reinterpret_cast<uintptr_t>(Info.AllocationBase), Info.Protect};
    }
  }

  bool QueryImageProt(uintptr_t Addr, DWORD ExpectedProt, size_t* AvailRegionBytes = nullptr, uintptr_t* AllocBase = nullptr) {
    for (size_t i = 0; i < Count; ++i) {
      if (Addr >= Regions[i].Base && Addr < Regions[i].End) {
        if (Regions[i].Protect != ExpectedProt) {
          return false;
        }
        if (AvailRegionBytes) {
          *AvailRegionBytes = Regions[i].End - Addr;
        }
        if (AllocBase) {
          *AllocBase = Regions[i].AllocBase;
        }
        return true;
      }
    }
    MEMORY_BASIC_INFORMATION Info {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Addr), &Info, sizeof(Info))) {
      return false;
    }
    if (Info.State != MEM_COMMIT || Info.Type != MEM_IMAGE || !Info.AllocationBase) {
      return false;
    }
    Seed(Info);
    if (Info.Protect != ExpectedProt) {
      return false;
    }
    if (AvailRegionBytes) {
      const uintptr_t RegionEnd = reinterpret_cast<uintptr_t>(Info.BaseAddress) + Info.RegionSize;
      *AvailRegionBytes = RegionEnd > Addr ? (RegionEnd - Addr) : 0;
    }
    if (AllocBase) {
      *AllocBase = reinterpret_cast<uintptr_t>(Info.AllocationBase);
    }
    return true;
  }
};


// Follows up to ARM64EC_FAST_LEAF_MAX_HOPS (3) tail-jump hops (`b rel26`, 3-insn `adrp+ldr+br`
// through committed PAGE_READONLY MEM_IMAGE IAT slots, and — when AllowIcallHelper is true for
// synthetic/inline fast leaves — LLD's 5-insn `__icall_helper_arm64ec` Main-IAT fallback ->
// unmodified 14B `.hexpthk` FFS) into committed PAGE_EXECUTE_READ MEM_IMAGE ARM64EC code.
bool ResolveFastLeafHopsInProcess(uintptr_t EntryAddr, FEXCore::Arm64ECFastLeafHopChain& OutChain, size_t& OutResolvedAvailBytes,
                                  bool& OutCrossDll, bool AllowIcallHelper = false, ImageRegionQueryCache* QueryCache = nullptr) {
  OutChain = {};
  OutResolvedAvailBytes = 0;
  OutCrossDll = false;

  if ((EntryAddr & 3U) != 0 || EntryAddr >= (1ULL << 47) || !RtlIsEcCode(EntryAddr)) {
    return false;
  }
  ImageRegionQueryCache LocalCache {};
  ImageRegionQueryCache& Cache = QueryCache ? *QueryCache : LocalCache;
  size_t EntryAvailBytes = 0;
  uintptr_t EntryAllocBase = 0;
  if (!Cache.QueryImageProt(EntryAddr, PAGE_EXECUTE_READ, &EntryAvailBytes, &EntryAllocBase) || EntryAvailBytes < sizeof(uint32_t)) {
    return false;
  }

  const auto ReadExecWords = [&](uint64_t Pc, uint32_t* OutInsns, size_t MaxWords) -> size_t {
    if ((Pc & 3ULL) != 0 || Pc >= (1ULL << 47) || MaxWords == 0) {
      return 0;
    }
    size_t Avail = 0;
    uintptr_t CurAllocBase = 0;
    if (!Cache.QueryImageProt(static_cast<uintptr_t>(Pc), PAGE_EXECUTE_READ, &Avail, &CurAllocBase) || Avail < sizeof(uint32_t)) {
      return 0;
    }
    if (CurAllocBase != EntryAllocBase) {
      OutCrossDll = true;
    }
    const size_t WantCount = std::min<size_t>(MaxWords, Avail / sizeof(uint32_t));
    const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(OutInsns, reinterpret_cast<const void*>(Pc), WantCount * sizeof(uint32_t));
    return Copied / sizeof(uint32_t);
  };

  const auto ReadExecCode = [&](uint64_t Pc, uint32_t (&Insns)[3]) -> size_t {
    return ReadExecWords(Pc, Insns, 3);
  };

  const auto ReadRoIatSlot = [&](uint64_t SlotAddr, uint64_t& OutTarget) -> bool {
    OutTarget = 0;
    if ((SlotAddr & 7ULL) != 0 || SlotAddr >= (1ULL << 47)) {
      return false;
    }
    size_t Avail = 0;
    uintptr_t SlotAllocBase = 0;
    if (!Cache.QueryImageProt(static_cast<uintptr_t>(SlotAddr), PAGE_READONLY, &Avail, &SlotAllocBase) || Avail < sizeof(uint64_t)) {
      return false;
    }
    if (SlotAllocBase != EntryAllocBase) {
      OutCrossDll = true;
    }
    return FEXCore::FaultSafeGuestRead::CopyGuestBytes(&OutTarget, reinterpret_cast<const void*>(SlotAddr), sizeof(OutTarget)) == sizeof(OutTarget);
  };

  const auto IsValidEcTarget = [&](uint64_t Target) -> bool {
    if (Target == 0 || (Target & 3ULL) != 0 || Target >= (1ULL << 47) || !RtlIsEcCode(Target)) {
      return false;
    }
    size_t Avail = 0;
    uintptr_t TargetAllocBase = 0;
    if (!Cache.QueryImageProt(static_cast<uintptr_t>(Target), PAGE_EXECUTE_READ, &Avail, &TargetAllocBase) || Avail < sizeof(uint32_t)) {
      return false;
    }
    if (TargetAllocBase != EntryAllocBase) {
      OutCrossDll = true;
    }
    return true;
  };

  bool ResolvedOk = false;
  if (AllowIcallHelper) {
    const auto ValidateIcallCheckSlot = [&](uint64_t HelperAddr, uint64_t CheckSlotAddr) -> bool {
      size_t HelperAvail = 0;
      uintptr_t HelperAllocBase = 0;
      if (!Cache.QueryImageProt(static_cast<uintptr_t>(HelperAddr), PAGE_EXECUTE_READ, &HelperAvail, &HelperAllocBase) || HelperAvail < 28) {
        return false;
      }
      if (HelperAllocBase != EntryAllocBase) {
        OutCrossDll = true;
      }
      return IsValidIcallCheckSlot(HelperAllocBase, CheckSlotAddr);
    };
    const auto CollapseTargetFfs = [&](uint64_t RawTarget, uint64_t& OutNativeEC) -> bool {
      OutNativeEC = 0;
      constexpr uint64_t MaxUserAddr = 1ULL << 47;
      if (RawTarget == 0 || (RawTarget & 0xFULL) != 0 || RawTarget >= MaxUserAddr || (MaxUserAddr - RawTarget) < FastLeafFFSLength ||
          RtlIsEcCode(RawTarget)) {
        return false;
      }
      size_t Avail = 0;
      uintptr_t FfsAllocBase = 0;
      if (!Cache.QueryImageProt(static_cast<uintptr_t>(RawTarget), PAGE_EXECUTE_READ, &Avail, &FfsAllocBase) || Avail < FastLeafFFSLength) {
        return false;
      }
      uint8_t FfsBytes[FastLeafFFSLength];
      if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(FfsBytes, reinterpret_cast<const void*>(RawTarget), FastLeafFFSLength) != FastLeafFFSLength) {
        return false;
      }
      uint64_t CandidateNativeEC {};
      if (!FEXCore::IsUnmodifiedArm64ECFfs(RawTarget, FfsBytes, CandidateNativeEC) || !IsValidEcTarget(CandidateNativeEC)) {
        return false;
      }
      if (FfsAllocBase != EntryAllocBase) {
        OutCrossDll = true;
      }
      OutNativeEC = CandidateNativeEC;
      return true;
    };
    ResolvedOk = FEXCore::ResolveArm64ECFastLeafHopsWithIcallHelper(EntryAddr, ReadExecWords, ReadRoIatSlot, IsValidEcTarget,
                                                                    ValidateIcallCheckSlot, CollapseTargetFfs, OutChain);
  } else {
    ResolvedOk = FEXCore::ResolveArm64ECFastLeafHops(EntryAddr, ReadExecCode, ReadRoIatSlot, IsValidEcTarget, OutChain);
  }
  if (!ResolvedOk) {
    return false;
  }

  uintptr_t FinalAllocBase = 0;
  if (!Cache.QueryImageProt(static_cast<uintptr_t>(OutChain.ResolvedAddr), PAGE_EXECUTE_READ, &OutResolvedAvailBytes, &FinalAllocBase) ||
      OutResolvedAvailBytes < sizeof(uint32_t)) {
    return false;
  }
  if (FinalAllocBase != EntryAllocBase) {
    OutCrossDll = true;
  }
  return true;
}

struct NoFPLeafVerification {
  static constexpr size_t MAX_PAGES = FEXCore::HLE::Arm64ECIndirectTarget::MAX_EXTRA_TRACKED_PAGES;

  bool Valid {false};
  bool NeedsQSave {false};
  bool CrossDll {false};
  FEXCore::Arm64ECFastLeafHopChain HopChain {};
  uint8_t PageCount {};
  std::array<uint64_t, MAX_PAGES> Pages {};
  std::array<FusedTrackedPage, MAX_PAGES> TrackedPageEntries {};
};

struct NoFPVerifyCacheSlot {
  uint64_t EntryAddr {};
  uint64_t MutationEpoch {};
  bool Populated {false};
  NoFPLeafVerification Result {};
};

constexpr size_t NOFP_VERIFY_CACHE_SIZE = 512;
static_assert((NOFP_VERIFY_CACHE_SIZE & (NOFP_VERIFY_CACHE_SIZE - 1)) == 0);
std::mutex NoFPVerifyCacheMutex {}; // Leaf lock: never acquired while holding ThreadCreationMutex.
std::array<NoFPVerifyCacheSlot, NOFP_VERIFY_CACHE_SIZE> NoFPVerifyCache {};

size_t NoFPVerifyCacheIndex(uint64_t EntryAddr) {
  return static_cast<size_t>(((EntryAddr >> 2) * 0x9E3779B97F4A7C15ULL) >> 55);
}

void InvalidateNoFPVerifyCacheSlot(uint64_t EntryAddr, uint64_t MutationEpoch) {
  const size_t CacheIdx = NoFPVerifyCacheIndex(EntryAddr);
  std::lock_guard Guard(NoFPVerifyCacheMutex);
  auto& Slot = NoFPVerifyCache[CacheIdx];
  if (Slot.Populated && Slot.EntryAddr == EntryAddr && Slot.MutationEpoch == MutationEpoch) {
    Slot.Populated = false;
  }
}

// Verifier for zero-FPCR fused bridges (`ExitFunctionECFusedNoFP_*` when `!NeedsQSave`,
// `ExitFunctionECFusedNoFPCR_*` when `NeedsQSave`).
// Follows 0..3 direct/RO-IAT hops via `ResolveFastLeafHopsInProcess` (never `__icall_helper_arm64ec`),
// runs a bounded same-image BFS (<= 32 functions, <= 1024 insns/function, <= 4096 total insns)
// using `VerifyArm64ECNoFPCRBody`, records every deduplicated exec and RO-IAT page, and memoizes
// results keyed by `(EntryAddr, NoFPMemoryMutationEpoch)` for O(1) repeated lookups.
bool VerifyNoFPLeafChainInProcess(uintptr_t EntryAddr, NoFPLeafVerification& Out, uint64_t& OutVerifiedEpoch,
                                  ImageRegionQueryCache* QueryCache = nullptr,
                                  const FEXCore::Arm64ECFastLeafHopChain* PreResolvedChain = nullptr, size_t PreResolvedAvailBytes = 0,
                                  bool PreResolvedCrossDll = false, uint64_t PreResolvedEpoch = 0) {
  Out = {};

  const uint64_t CurEpoch = NoFPMemoryMutationEpoch.load(std::memory_order_acquire);
  OutVerifiedEpoch = CurEpoch;
  // Only reuse caller-provided RegionCache / PreResolvedChain when no memory mutation has
  // advanced NoFPMemoryMutationEpoch since the caller captured them.
  const bool PreResolvedFresh = (PreResolvedEpoch != 0 && CurEpoch == PreResolvedEpoch);
  ImageRegionQueryCache LocalCache {};
  ImageRegionQueryCache& Cache = (QueryCache && PreResolvedFresh) ? *QueryCache : LocalCache;

  const size_t CacheIdx = NoFPVerifyCacheIndex(EntryAddr);
  {
    std::lock_guard Guard(NoFPVerifyCacheMutex);
    const auto& Slot = NoFPVerifyCache[CacheIdx];
    if (Slot.Populated && Slot.EntryAddr == EntryAddr && Slot.MutationEpoch == CurEpoch) {
      Out = Slot.Result;
      return Out.Valid;
    }
  }

  size_t ResolvedAvailBytes = 0;
  if (PreResolvedFresh && PreResolvedChain && PreResolvedChain->ResolvedAddr != 0 && PreResolvedAvailBytes >= sizeof(uint32_t)) {
    Out.HopChain = *PreResolvedChain;
    ResolvedAvailBytes = PreResolvedAvailBytes;
    Out.CrossDll = PreResolvedCrossDll;
  } else if (!ResolveFastLeafHopsInProcess(EntryAddr, Out.HopChain, ResolvedAvailBytes, Out.CrossDll, /*AllowIcallHelper=*/false, &Cache)) {
    return false;
  }

  uintptr_t ResolvedAllocBase = 0;
  size_t CheckAvail = 0;
  if (!Cache.QueryImageProt(static_cast<uintptr_t>(Out.HopChain.ResolvedAddr), PAGE_EXECUTE_READ, &CheckAvail, &ResolvedAllocBase) ||
      CheckAvail < sizeof(uint32_t)) {
    return false;
  }

  auto StoreCacheResult = [&](const NoFPLeafVerification& Result) {
    if (NoFPMemoryMutationEpoch.load(std::memory_order_acquire) == CurEpoch) {
      std::lock_guard Guard(NoFPVerifyCacheMutex);
      NoFPVerifyCache[CacheIdx] = {
        .EntryAddr = EntryAddr,
        .MutationEpoch = CurEpoch,
        .Populated = true,
        .Result = Result,
      };
    }
  };

  auto FailAndCache = [&]() -> bool {
    Out = {};
    StoreCacheResult(Out);
    return false;
  };

  auto AddTrackedRange = [&](uint64_t Addr, uint64_t Len, uint64_t AllocBase, uint32_t ExpectedProt) -> bool {
    if (Len == 0) {
      return false;
    }
    const PageInterval IV = PageIntervalFor(Addr, Len);
    for (uint64_t Page = IV.Start; Page < IV.End; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      bool Seen = false;
      for (uint8_t i = 0; i < Out.PageCount; ++i) {
        if (Out.TrackedPageEntries[i].Page == Page) {
          if (Out.TrackedPageEntries[i].ExpectedProt != ExpectedProt || Out.TrackedPageEntries[i].AllocBase != AllocBase) {
            return false;
          }
          Seen = true;
          break;
        }
      }
      if (!Seen) {
        if (Out.PageCount >= NoFPLeafVerification::MAX_PAGES) {
          return false;
        }
        Out.Pages[Out.PageCount] = Page;
        Out.TrackedPageEntries[Out.PageCount] = {Page, AllocBase, ExpectedProt};
        ++Out.PageCount;
      }
    }
    return true;
  };

  if (Out.HopChain.HopCount > 0) {
    uintptr_t EntryAllocBase = 0;
    size_t EntryAvail = 0;
    const uint32_t EntryBytes = Out.HopChain.HopSiteBytes[0] ? Out.HopChain.HopSiteBytes[0] : 4U;
    if (!Cache.QueryImageProt(EntryAddr, PAGE_EXECUTE_READ, &EntryAvail, &EntryAllocBase) || EntryAvail < EntryBytes ||
        !AddTrackedRange(EntryAddr, EntryBytes, EntryAllocBase, PAGE_EXECUTE_READ)) {
      return FailAndCache();
    }
    for (uint8_t h = 0; h < Out.HopChain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
      if (Out.HopChain.IatSlotAddr[h] != 0) {
        uintptr_t SlotAllocBase = 0;
        size_t SlotAvail = 0;
        if (!Cache.QueryImageProt(static_cast<uintptr_t>(Out.HopChain.IatSlotAddr[h]), PAGE_READONLY, &SlotAvail, &SlotAllocBase) ||
            SlotAvail < sizeof(uint64_t) || !AddTrackedRange(Out.HopChain.IatSlotAddr[h], sizeof(uint64_t), SlotAllocBase, PAGE_READONLY)) {
          return FailAndCache();
        }
      }
      if (h + 1 < Out.HopChain.HopCount && Out.HopChain.HopTargetAddr[h] != 0) {
        uintptr_t HopAllocBase = 0;
        size_t HopAvail = 0;
        const uint32_t HopBytes = Out.HopChain.HopSiteBytes[h + 1] ? Out.HopChain.HopSiteBytes[h + 1] : 4U;
        if (!Cache.QueryImageProt(static_cast<uintptr_t>(Out.HopChain.HopTargetAddr[h]), PAGE_EXECUTE_READ, &HopAvail, &HopAllocBase) ||
            HopAvail < HopBytes || !AddTrackedRange(Out.HopChain.HopTargetAddr[h], HopBytes, HopAllocBase, PAGE_EXECUTE_READ)) {
          return FailAndCache();
        }
      }
    }
  }

  constexpr size_t MaxFunctions = 32;
  constexpr size_t MaxFuncWords = 1024;
  constexpr size_t MaxTotalWords = 4096;

  std::array<uint64_t, MaxFunctions> Visited {};
  size_t VisitedCount = 0;
  Visited[VisitedCount++] = Out.HopChain.ResolvedAddr;
  size_t QueueHead = 0;
  size_t TotalWordsScanned = 0;
  bool AnyNeedsQSave = false;

  uint32_t FuncWords[MaxFuncWords];
  while (QueueHead < VisitedCount) {
    const uint64_t FuncAddr = Visited[QueueHead++];
    if (FuncAddr == 0 || (FuncAddr & 3ULL) != 0 || FuncAddr >= (1ULL << 47) || !RtlIsEcCode(FuncAddr)) {
      return FailAndCache();
    }
    size_t FuncAvailBytes = 0;
    uintptr_t FuncAllocBase = 0;
    if (!Cache.QueryImageProt(static_cast<uintptr_t>(FuncAddr), PAGE_EXECUTE_READ, &FuncAvailBytes, &FuncAllocBase) ||
        FuncAllocBase != ResolvedAllocBase || FuncAvailBytes < sizeof(uint32_t)) {
      return FailAndCache();
    }
    if (TotalWordsScanned >= MaxTotalWords) {
      return FailAndCache();
    }
    const size_t RemWords = MaxTotalWords - TotalWordsScanned;
    const size_t ReadWords = std::min({MaxFuncWords, RemWords, FuncAvailBytes / sizeof(uint32_t)});
    if (ReadWords == 0) {
      return FailAndCache();
    }
    const size_t CopiedBytes =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(FuncWords, reinterpret_cast<const void*>(FuncAddr), ReadWords * sizeof(uint32_t));
    const auto BodyRes = FEXCore::VerifyArm64ECNoFPCRBody(FuncWords, CopiedBytes / sizeof(uint32_t), FuncAddr, /*AllowSubTargets=*/true);
    if (!BodyRes.Verified || BodyRes.VerifiedBytes == 0 || FuncAvailBytes < BodyRes.VerifiedBytes) {
      return FailAndCache();
    }
    TotalWordsScanned += BodyRes.VerifiedBytes / sizeof(uint32_t);
    AnyNeedsQSave |= BodyRes.NeedsQSave;

    if (!AddTrackedRange(FuncAddr, BodyRes.VerifiedBytes, ResolvedAllocBase, PAGE_EXECUTE_READ)) {
      return FailAndCache();
    }

    for (uint8_t i = 0; i < BodyRes.SubTargetCount; ++i) {
      const uint64_t SubAddr = BodyRes.SubTargets[i];
      bool AlreadyVisited = false;
      for (size_t j = 0; j < VisitedCount; ++j) {
        if (Visited[j] == SubAddr) {
          AlreadyVisited = true;
          break;
        }
      }
      if (!AlreadyVisited) {
        if (VisitedCount >= MaxFunctions) {
          return FailAndCache();
        }
        Visited[VisitedCount++] = SubAddr;
      }
    }
  }

  if (NoFPMemoryMutationEpoch.load(std::memory_order_acquire) != CurEpoch) {
    Out = {};
    return false;
  }
  Out.NeedsQSave = AnyNeedsQSave;
  Out.Valid = Out.PageCount != 0;
  StoreCacheResult(Out);
  return Out.Valid;
}

bool TryTrackFusedNoFPEntryPagesLocked(const NoFPLeafVerification& Info, uint64_t ExpectedMutationEpoch) {
  if (!Info.Valid || RetToEntryFastReturnEnabled == 0 || FusedEntryGloballyRevoked.load(std::memory_order_acquire) ||
      FusedNoFPEntryGloballyRevoked.load(std::memory_order_acquire) ||
      NoFPMemoryMutationEpoch.load(std::memory_order_acquire) != ExpectedMutationEpoch) {
    return false;
  }

  std::array<FusedTrackedPage, NoFPLeafVerification::MAX_PAGES> ToInsert {};
  size_t InsertCount = 0;
  for (uint8_t i = 0; i < Info.PageCount; ++i) {
    const auto& Needed = Info.TrackedPageEntries[i];
    const size_t ExistingIdx = FusedNoFPTrackedPages.Find(Needed.Page);
    if (ExistingIdx != MAX_FUSED_TRACKED_PAGES) {
      if (FusedNoFPTrackedPages.Entries[ExistingIdx].ExpectedProt != Needed.ExpectedProt ||
          FusedNoFPTrackedPages.Entries[ExistingIdx].AllocBase != Needed.AllocBase) {
        return false;
      }
    } else {
      ToInsert[InsertCount++] = Needed;
    }
  }

  if (FusedNoFPTrackedPages.Count + InsertCount > MAX_FUSED_TRACKED_PAGES) {
    return false;
  }

  // Re-verify newly inserted pages and RO IAT slots under ThreadCreationMutex so a VirtualProtect
  // that completed before we acquired the lock cannot slip past revocation tracking.
  if (InsertCount > 0) {
    for (size_t i = 0; i < InsertCount; ++i) {
      uintptr_t CurBase = 0;
      if (ToInsert[i].ExpectedProt == PAGE_EXECUTE_READ) {
        if (!IsImagePageExecuteRead(static_cast<uintptr_t>(ToInsert[i].Page), nullptr, &CurBase) || CurBase != ToInsert[i].AllocBase) {
          return false;
        }
      } else if (ToInsert[i].ExpectedProt == PAGE_READONLY) {
        if (!IsImagePageReadOnly(static_cast<uintptr_t>(ToInsert[i].Page), nullptr, &CurBase) || CurBase != ToInsert[i].AllocBase) {
          return false;
        }
      } else {
        return false;
      }
    }
    for (uint8_t h = 0; h < Info.HopChain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
      if (Info.HopChain.IatSlotAddr[h] != 0) {
        uint64_t CurTarget = 0;
        if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&CurTarget, reinterpret_cast<const void*>(Info.HopChain.IatSlotAddr[h]),
                                                        sizeof(CurTarget)) != sizeof(CurTarget) ||
            CurTarget != Info.HopChain.HopTargetAddr[h]) {
          return false;
        }
      }
    }
  }

  for (size_t i = 0; i < InsertCount; ++i) {
    FusedNoFPTrackedPages.Insert(ToInsert[i]);
    if (ToInsert[i].ExpectedProt != PAGE_EXECUTE_READ) {
      const uint32_t Bit = FusedPageBloomBit(ToInsert[i].Page);
      FusedNoFPNonExecPageBloom[Bit >> 6].fetch_or(1ULL << (Bit & 63U), std::memory_order_release);
      FusedNoFPNonExecPageCount.fetch_add(1, std::memory_order_release);
    }
  }
  return true;
}

bool IsPcInRegisteredDirectLeaf(uint64_t Pc, uint64_t TargetNativeECAddr) {
  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(TargetNativeECAddr)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Entry = FastLeafEntries[Cur - 1];
    if (!Entry.Unmapped.load(std::memory_order_acquire) && IsDirectLeafKind(Entry.Kind) && Entry.NativeECAddr == TargetNativeECAddr) {
      const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
      if (FEXCore::IsPcInArm64ECFastLeafChain(Pc, Entry.NativeECAddr, ResolvedAddr, Entry.VerifiedBodySize, Entry.HopCount,
                                              Entry.HopTargetAddr, Entry.HopSiteBytes)) {
        return true;
      }
    }
  }
  return false;
}

uintptr_t ResolveNtDllNativeEC(HMODULE NtDll, const char* Name) {
  if (!NtDll || !NtDllRedirectionLUT || NtDllRedirectionLUTSize == 0) {
    return 0;
  }

  const uintptr_t FFS = reinterpret_cast<uintptr_t>(GetProcAddress(NtDll, Name));
  if (!FFS || FFS < NtDllBase || (FFS - NtDllBase) >= NtDllRedirectionLUTSize) {
    return 0;
  }

  const uint32_t DestRVA = NtDllRedirectionLUT[FFS - NtDllBase];
  return DestRVA ? (NtDllBase + DestRVA) : 0;
}

size_t VerifyWineReleaseSRWExBody(HMODULE NtDll, uintptr_t NativeEC, size_t NativeAvailBytes) {
  if ((NativeEC & 3U) != 0) {
    return 0;
  }
  const uintptr_t WakeSingle = ResolveNtDllNativeEC(NtDll, "RtlWakeAddressSingle");
  const uintptr_t WakeAll = ResolveNtDllNativeEC(NtDll, "RtlWakeAddressAll");
  if (!WakeSingle || !WakeAll) {
    return 0;
  }
  const size_t MaxInsns = std::min<size_t>(96, NativeAvailBytes / sizeof(uint32_t));
  return FEXCore::VerifyWineReleaseSRWExBody(reinterpret_cast<const uint32_t*>(NativeEC), MaxInsns, NativeEC, WakeSingle, WakeAll);
}

// Verifies and records one ARM64EC fast leaf: FFS is the x64-callable fast-forward sequence in
// the module's .hexpthk section and NativeEC the ARM64EC implementation it jumps to. Callers
// must make sure nothing can rewrite either page concurrently (ProcessInit, or ThreadCreationMutex
// held so that RevokeArm64ECFastLeavesInRangeLocked cannot run in between).
bool RegisterFastLeafAtFFS(uintptr_t FFS, uintptr_t NativeEC, const char* Name, FEXCore::HLE::Arm64ECFastLeafKind Kind,
                           HMODULE NtDll = nullptr) {
  const bool IsDirectLeaf = IsDirectLeafKind(Kind);
  if (NativeEC >= (1ULL << 47) || !RtlIsEcCode(NativeEC)) {
    return false;
  }

  size_t FFSAvailBytes = 0;
  if (!IsImagePageExecuteRead(FFS, &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength) {
    return false;
  }

  // Verify unmodified 14-byte ARM64EC .hexpthk fast-forward sequence:
  //   48 8b c4          mov rax, rsp
  //   48 89 58 20       mov [rax + 0x20], rbx
  //   55                push rbp
  //   5d                pop rbp
  //   e9 <rel32>        jmp NativeEC
  static constexpr uint8_t ExpectedFFS[10] = {0x48, 0x8B, 0xC4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5D, 0xE9};
  if (std::memcmp(reinterpret_cast<const void*>(FFS), ExpectedFFS, sizeof(ExpectedFFS)) != 0) {
    return false;
  }
  int32_t Rel32 {};
  std::memcpy(&Rel32, reinterpret_cast<const void*>(FFS + sizeof(ExpectedFFS)), sizeof(Rel32));
  if (static_cast<uint64_t>(static_cast<int64_t>(FFS + 14) + static_cast<int64_t>(Rel32)) != NativeEC) {
    return false;
  }

  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeEC)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Existing = FastLeafEntries[Cur - 1];
    if (!Existing.Unmapped.load(std::memory_order_acquire) && Existing.FFSAddr == FFS && Existing.NativeECAddr == NativeEC) {
      return false;
    }
  }

  FEXCore::Arm64ECFastLeafHopChain Chain {};
  size_t ResolvedAvailBytes = 0;
  bool CrossDll = false;
  if (!ResolveFastLeafHopsInProcess(NativeEC, Chain, ResolvedAvailBytes, CrossDll, /*AllowIcallHelper=*/!IsDirectLeaf)) {
    return false;
  }

  const bool IsFloatMathLeaf = Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF || Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F ||
                               Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastExpF || Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastSinF ||
                               Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastCosF || Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F ||
                               Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F;
  // Reject IAT hop scratch registers that clobber live argument registers for this leaf kind.
  if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove || Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet) {
    if ((Chain.ClobberedRegMask & ((1U << 0) | (1U << 1) | (1U << 2))) != 0) {
      return false;
    }
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue) {
    if ((Chain.ClobberedRegMask & ((1U << 0) | (1U << 1))) != 0) {
      return false;
    }
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1) {
    if ((Chain.ClobberedRegMask & (1U << 1)) != 0) {
      return false;
    }
  } else if (
    Kind != FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg && Kind != FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe &&
    Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId && Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId &&
    Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError && Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread &&
    Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess && Kind != FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap &&
    !IsFloatMathLeaf) {
    if (Chain.ClobbersX0) {
      return false;
    }
  }

  uint32_t VerifiedBodySize = 0;
  if (IsDirectLeaf) {
    const size_t MaxInsns = std::min<size_t>(128, ResolvedAvailBytes / sizeof(uint32_t));
    uint32_t Insns[128];
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(Insns, reinterpret_cast<const void*>(Chain.ResolvedAddr), MaxInsns * sizeof(uint32_t));
    const size_t BodyBytes = FEXCore::VerifyArm64ECPureLeaf(Insns, Copied / sizeof(uint32_t));
    if (BodyBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC direct leaf {} (failed pure-leaf instruction verifier)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(BodyBytes);
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue) {
    const size_t MaxInsns = std::min<size_t>(96, ResolvedAvailBytes / sizeof(uint32_t));
    uint32_t Insns[96];
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(Insns, reinterpret_cast<const void*>(Chain.ResolvedAddr), MaxInsns * sizeof(uint32_t));
    const size_t BodyBytes = FEXCore::VerifyWineTlsSetValueBody(Insns, Copied / sizeof(uint32_t));
    if (BodyBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC fast leaf {} (native body failed VerifyWineTlsSetValueBody)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(BodyBytes);
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue) {
    const size_t MaxInsns = std::min<size_t>(96, ResolvedAvailBytes / sizeof(uint32_t));
    uint32_t Insns[96];
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(Insns, reinterpret_cast<const void*>(Chain.ResolvedAddr), MaxInsns * sizeof(uint32_t));
    const size_t BodyBytes = FEXCore::VerifyWineTlsGetValueBody(Insns, Copied / sizeof(uint32_t));
    if (BodyBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC fast leaf {} (native body failed VerifyWineTlsGetValueBody)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(BodyBytes);
  } else if (FEXCore::HLE::IsArm64ECInlinePureTEBLeafKind(Kind)) {
    const size_t MaxInsns = std::min<size_t>(64, ResolvedAvailBytes / sizeof(uint32_t));
    uint32_t Insns[64];
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(Insns, reinterpret_cast<const void*>(Chain.ResolvedAddr), MaxInsns * sizeof(uint32_t));
    const size_t InsnCount = Copied / sizeof(uint32_t);
    const size_t PureBytes = FEXCore::VerifyArm64ECPureLeaf(Insns, InsnCount);
    size_t SemanticBytes = 0;
    switch (Kind) {
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId:
      SemanticBytes = FEXCore::VerifyArm64ECTebLoad32Leaf(Insns, InsnCount, 0x48);
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId:
      SemanticBytes = FEXCore::VerifyArm64ECTebLoad32Leaf(Insns, InsnCount, 0x40);
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError:
      SemanticBytes = FEXCore::VerifyArm64ECTebLoad32Leaf(Insns, InsnCount, 0x68);
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError:
      SemanticBytes = FEXCore::VerifyArm64ECTebStore32Leaf(Insns, InsnCount, 0x68);
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread:
      SemanticBytes = FEXCore::VerifyArm64ECConstRet64Leaf(Insns, InsnCount, ~uint64_t {1});
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess:
      SemanticBytes = FEXCore::VerifyArm64ECConstRet64Leaf(Insns, InsnCount, ~uint64_t {0});
      break;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap:
      SemanticBytes = FEXCore::VerifyArm64ECGetProcessHeapLeaf(Insns, InsnCount);
      break;
    default: break;
    }
    if (PureBytes == 0 || SemanticBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC inline TEB leaf {} (failed pure-leaf or semantic verifier)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(std::max(PureBytes, SemanticBytes));
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx) {
    const size_t BodyBytes = VerifyWineReleaseSRWExBody(NtDll, static_cast<uintptr_t>(Chain.ResolvedAddr), ResolvedAvailBytes);
    if (BodyBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC fast leaf {} (native body does not match 64-bit shared_waiters SRWLock)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(BodyBytes);
  }

  const size_t Idx = FastLeafCount.load(std::memory_order_relaxed);
  if (Idx >= MAX_ARM64EC_FAST_LEAVES) {
    return false;
  }
  auto& Slot = FastLeafEntries[Idx];
  Slot.NativeECAddr = NativeEC;
  Slot.ResolvedNativeECAddr = Chain.ResolvedAddr;
  Slot.FFSAddr = FFS;
  Slot.VerifiedBodySize = VerifiedBodySize;
  Slot.Kind = Kind;
  Slot.HopCount = Chain.HopCount;
  Slot.CrossDll = CrossDll;
  Slot.HopTargetAddr = Chain.HopTargetAddr;
  Slot.IatSlotAddr = Chain.IatSlotAddr;
  Slot.HopSiteBytes = Chain.HopSiteBytes;
  Slot.TargetFfsAddr = Chain.TargetFfsAddr;
  Slot.IcallHelperAddr = Chain.IcallHelperAddr;
  Slot.IcallCheckSlotAddr = Chain.IcallCheckSlotAddr;
  Slot.CodeHashLen = static_cast<uint32_t>(std::min<size_t>(VerifiedBodySize ? VerifiedBodySize : 32, ResolvedAvailBytes));
  Slot.CodeHash = HashLeafCode(FFS, Chain, Slot.CodeHashLen);
  PublishFastLeafEntryLocked(Idx);
  if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastQPC) {
    const size_t QpcIdx = FastQPCNativeECAddrCount.load(std::memory_order_relaxed);
    if (QpcIdx < MAX_FAST_QPC_TARGETS) {
      FastQPCNativeECAddrs[QpcIdx].store(NativeEC, std::memory_order_release);
      FastQPCNativeECAddrCount.store(QpcIdx + 1, std::memory_order_release);
    }
  }
  return true;
}


bool RegisterNtDllFastLeaf(HMODULE NtDll, const char* Name, FEXCore::HLE::Arm64ECFastLeafKind Kind) {
  const bool IsDirectLeaf = IsDirectLeafKind(Kind);
  const bool RevokeKindOnFailure = !IsDirectLeaf && !FEXCore::HLE::IsArm64ECInlineTEBLeafKind(Kind);
  const auto FailRegistration = [&]() {
    if (RevokeKindOnFailure) {
      RevokedFastLeafMask.fetch_or(1ULL << FEXCore::ToUnderlying(Kind), std::memory_order_release);
    }
    return false;
  };

  if (!NtDllRedirectionLUT || NtDllRedirectionLUTSize == 0) {
    return FailRegistration();
  }

  const uintptr_t FFS = reinterpret_cast<uintptr_t>(GetProcAddress(NtDll, Name));
  if (!FFS || FFS < NtDllBase || (FFS - NtDllBase) >= NtDllRedirectionLUTSize) {
    return FailRegistration();
  }

  const uint32_t DestRVA = NtDllRedirectionLUT[FFS - NtDllBase];
  if (!DestRVA) {
    return FailRegistration();
  }
  const uintptr_t NativeEC = NtDllBase + DestRVA;
  if (!RegisterFastLeafAtFFS(FFS, NativeEC, Name, Kind, NtDll)) {
    return FailRegistration();
  }
  return true;
}

void InitArm64ECFastLeaves(HMODULE NtDll) {
  const auto* QpcInfo = reinterpret_cast<const FEXCore::Core::WineQpcArm64Info*>(GetProcAddress(NtDll, "__wine_qpc_arm64_info"));
  if (QpcInfo && QpcInfo->version == FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION) {
    WineQpcArm64InfoPtr.store(reinterpret_cast<uint64_t>(QpcInfo), std::memory_order_release);
    RegisterNtDllFastLeaf(NtDll, "RtlQueryPerformanceCounter", FEXCore::HLE::Arm64ECFastLeafKind::FastQPC);
    if (HMODULE KernelBase = ::GetModuleHandleW(L"kernelbase.dll")) {
      RegisterKernelFastQPCAtImageMapLocked(reinterpret_cast<uintptr_t>(KernelBase), "kernelbase.dll");
    }
    if (HMODULE Kernel32 = ::GetModuleHandleW(L"kernel32.dll")) {
      RegisterKernelFastQPCAtImageMapLocked(reinterpret_cast<uintptr_t>(Kernel32), "kernel32.dll");
    }
  } else {
    RevokedFastLeafMask.fetch_or(1ULL << FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC),
                                 std::memory_order_release);
  }

  // FastEnterCS / FastLeaveCS assume Wine's RTL_CRITICAL_SECTION.LockCount
  // encoding (-1 unlocked -> 0 uncontended locked); native Windows uses bit 0
  // (-1 -> -2). Similarly, FastAcquireSRWEx/Sh and FastReleaseSRWSh assume
  // Wine's struct srw_lock layout (low16 = exclusive_waiters, high16 = owners).
  // FastReleaseSRWEx is additionally gated by VerifyWineReleaseSRWExBody() so
  // it only activates when ntdll tracks shared_waiters in the upper 32 bits
  // and skips RtlWakeAddressAll on uncontended release (stock Wine is rejected).
  // Restrict these synthetic paths to Wine runtimes.
  if (GetProcAddress(NtDll, "wine_get_version") != nullptr) {
    RegisterNtDllFastLeaf(NtDll, "RtlEnterCriticalSection", FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS);
    RegisterNtDllFastLeaf(NtDll, "RtlLeaveCriticalSection", FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS);
    RegisterNtDllFastLeaf(NtDll, "RtlAcquireSRWLockExclusive", FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx);
    RegisterNtDllFastLeaf(NtDll, "RtlAcquireSRWLockShared", FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh);
    RegisterNtDllFastLeaf(NtDll, "RtlReleaseSRWLockShared", FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh);
    RegisterNtDllFastLeaf(NtDll, "RtlReleaseSRWLockExclusive", FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx);
  }

  if (!RegisterNtDllFastLeaf(NtDll, "RtlGetLastWin32Error", FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError)) {
    RegisterNtDllFastLeaf(NtDll, "RtlGetLastWin32Error", FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg);
  }
  if (!RegisterNtDllFastLeaf(NtDll, "RtlSetLastWin32Error", FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError)) {
    RegisterNtDllFastLeaf(NtDll, "RtlSetLastWin32Error", FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg);
  }

  static constexpr const char* Direct0ArgExports[] = {
    "NtGetTickCount",
    "NtCurrentTeb",
    "RtlGetCurrentPeb",
    "RtlGetLastNtStatus",
    "RtlGetCurrentProcessorNumber",
  };
  for (const char* Name : Direct0ArgExports) {
    RegisterNtDllFastLeaf(NtDll, Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg);
  }

  static constexpr const char* Direct1ArgExports[] = {
    "RtlQueryPerformanceFrequency",
    "RtlTryEnterCriticalSection",
    "RtlIsCriticalSectionLocked",
    "RtlIsCriticalSectionLockedByThread",
    "RtlTryAcquireSRWLockExclusive",
    "RtlTryAcquireSRWLockShared",
    "RtlInitializeSRWLock",
    "RtlInitializeConditionVariable",
    "RtlGetCurrentProcessorNumberEx",
    "RtlQueryDepthSList",
    "RtlFirstEntrySList",
  };
  for (const char* Name : Direct1ArgExports) {
    RegisterNtDllFastLeaf(NtDll, Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg);
  }

  // Standard ISO C / Win64 ABI memory operations (single-4K-page fast leaves).
  RegisterNtDllFastLeaf(NtDll, "memcpy", FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove);
  RegisterNtDllFastLeaf(NtDll, "memmove", FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove);
  RegisterNtDllFastLeaf(NtDll, "memset", FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet);

  LogMan::Msg::IFmt("FEX: Registered {} ARM64EC fast-leaf ntdll exports (qpc_info={})", FastLeafCount.load(std::memory_order_relaxed),
                    WineQpcArm64InfoPtr.load(std::memory_order_relaxed) != 0);
}

FEXCore::HLE::Arm64ECFastLeafKind LookupArm64ECFastLeaf(uint64_t NativeECAddress) {
  const uint64_t Revoked = RevokedFastLeafMask.load(std::memory_order_acquire);
  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddress)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Entry = FastLeafEntries[Cur - 1];
    if (!Entry.Unmapped.load(std::memory_order_acquire) && Entry.NativeECAddr == NativeECAddress && Entry.Active.load(std::memory_order_acquire)) {
      if (Revoked & (1ULL << FEXCore::ToUnderlying(Entry.Kind))) {
        return FEXCore::HLE::Arm64ECFastLeafKind::None;
      }
      return Entry.Kind;
    }
  }
  return FEXCore::HLE::Arm64ECFastLeafKind::None;
}

// Registers a verified pure leaf auto-discovered in an arbitrary MEM_IMAGE DLL (e.g. d3d12core,
// dxgi, user32, ucrtbase), including 1-hop/2-hop `b` / `PAGE_READONLY` IAT wrappers, into
// FastLeafEntries. Caller holds ThreadCreationMutex.
FEXCore::HLE::Arm64ECFastLeafKind TryRegisterAutoDirectLeafLocked(uint64_t BlockEntry, uint64_t NativeECAddr,
                                                                  FEXCore::Arm64ECPureLeafSafetyResult SafetyResult,
                                                                  const FEXCore::Arm64ECFastLeafHopChain& ExpectedChain, bool& OutCrossDll) {
  if (SafetyResult.Safety == FEXCore::Arm64ECPureLeafSafety::Unsafe || SafetyResult.VerifiedBytes == 0) {
    return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }

  FEXCore::HLE::Arm64ECFastLeafKind CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::None;
  switch (SafetyResult.Safety) {
  case FEXCore::Arm64ECPureLeafSafety::PureNoUserMem: CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg; break;
  case FEXCore::Arm64ECPureLeafSafety::PureSinglePtrX0: CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg; break;
  case FEXCore::Arm64ECPureLeafSafety::PureReadOnlyOrAtomic: CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe; break;
  case FEXCore::Arm64ECPureLeafSafety::PureAlignedWriteX0: CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0; break;
  case FEXCore::Arm64ECPureLeafSafety::PureAlignedWriteX1: CandidateKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1; break;
  default: return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }

  auto HopClobbersRequiredGuardArg = [](FEXCore::HLE::Arm64ECFastLeafKind Kind, const FEXCore::Arm64ECFastLeafHopChain& Chain) -> bool {
    if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg || Kind == FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0) {
      return Chain.ClobbersX0;
    }
    if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1) {
      return (Chain.ClobberedRegMask & (1U << 1)) != 0;
    }
    return false;
  };
  if (HopClobbersRequiredGuardArg(CandidateKind, ExpectedChain)) {
    return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }
  const uint64_t KindBit = 1ULL << FEXCore::ToUnderlying(CandidateKind);
  if ((RevokedFastLeafMask.load(std::memory_order_acquire) & KindBit) != 0) {
    return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
  }

  const size_t Count = FastLeafCount.load(std::memory_order_relaxed);

  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddr)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Entry = FastLeafEntries[Cur - 1];
    if (!Entry.Unmapped.load(std::memory_order_acquire) && Entry.NativeECAddr == NativeECAddr) {
      OutCrossDll = Entry.CrossDll;
      if (Entry.Active.load(std::memory_order_acquire) &&
          (RevokedFastLeafMask.load(std::memory_order_acquire) & (1ULL << FEXCore::ToUnderlying(Entry.Kind))) == 0) {
        return Entry.Kind;
      }
      return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
    }
  }

  if (Count >= MAX_ARM64EC_FAST_LEAVES) {
    return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }

  // Re-verify the entire hop chain (PAGE_EXECUTE_READ code + PAGE_READONLY IAT slots) under
  // ThreadCreationMutex so no VirtualProtect or unload raced with lock-free JIT decode.
  FEXCore::Arm64ECFastLeafHopChain LockedChain {};
  size_t ResolvedAvailBytes = 0;
  bool LockedCrossDll = false;
  if (!ResolveFastLeafHopsInProcess(static_cast<uintptr_t>(NativeECAddr), LockedChain, ResolvedAvailBytes, LockedCrossDll) ||
      LockedChain.ResolvedAddr != ExpectedChain.ResolvedAddr || LockedChain.HopCount != ExpectedChain.HopCount ||
      LockedChain.HopTargetAddr != ExpectedChain.HopTargetAddr || LockedChain.IatSlotAddr != ExpectedChain.IatSlotAddr ||
      LockedChain.HopSiteBytes != ExpectedChain.HopSiteBytes || ResolvedAvailBytes < SafetyResult.VerifiedBytes) {
    return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }
  if (HopClobbersRequiredGuardArg(CandidateKind, LockedChain)) {
    return FEXCore::HLE::Arm64ECFastLeafKind::None;
  }

  uint64_t RecordedFFS = 0;
  uint64_t RecordedHash = 0;
  size_t FFSAvailBytes = 0;
  if (BlockEntry != 0 && IsImagePageExecuteRead(static_cast<uintptr_t>(BlockEntry), &FFSAvailBytes) && FFSAvailBytes >= FastLeafFFSLength) {
    uint8_t FFSBytes[FastLeafFFSLength];
    uint64_t FFSTarget {};
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(FFSBytes, reinterpret_cast<const void*>(BlockEntry), FastLeafFFSLength) == FastLeafFFSLength &&
        FEXCore::IsUnmodifiedArm64ECFfs(BlockEntry, FFSBytes, FFSTarget) && FFSTarget == NativeECAddr) {
      RecordedFFS = BlockEntry;
      RecordedHash = HashLeafCode(RecordedFFS, LockedChain, SafetyResult.VerifiedBytes);
    }
  }

  auto& Slot = FastLeafEntries[Count];
  Slot.NativeECAddr = NativeECAddr;
  Slot.ResolvedNativeECAddr = LockedChain.ResolvedAddr;
  Slot.FFSAddr = RecordedFFS;
  Slot.VerifiedBodySize = SafetyResult.VerifiedBytes;
  Slot.Kind = CandidateKind;
  Slot.HopCount = LockedChain.HopCount;
  Slot.CrossDll = LockedCrossDll;
  Slot.HopTargetAddr = LockedChain.HopTargetAddr;
  Slot.IatSlotAddr = LockedChain.IatSlotAddr;
  Slot.HopSiteBytes = LockedChain.HopSiteBytes;
  Slot.TargetFfsAddr = LockedChain.TargetFfsAddr;
  Slot.IcallHelperAddr = LockedChain.IcallHelperAddr;
  Slot.IcallCheckSlotAddr = LockedChain.IcallCheckSlotAddr;
  Slot.CodeHashLen = SafetyResult.VerifiedBytes;
  Slot.CodeHash = RecordedHash;
  PublishFastLeafEntryLocked(Count);
  OutCrossDll = LockedCrossDll;
  return CandidateKind;
}

struct KernelFastLeafSpec {
  const char* Name;
  FEXCore::HLE::Arm64ECFastLeafKind Kind;
};

// Hot Win32 TEB/TLS exports that inline directly at direct-CALL sites after passing both
// VerifyArm64ECPureLeaf (except TlsGetValue, whose >=64 slow path uses its own semantic verifier)
// and an exact semantic verifier. If a different DLL build fails semantic verification,
// TryRegisterKernelDirectLeaves falls back to Direct0Arg (still gated by VerifyArm64ECPureLeaf).
constexpr KernelFastLeafSpec KernelInlineTEBLeafExports[] = {
  {"TlsGetValue", FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue},
  {"GetCurrentThreadId", FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId},
  {"GetCurrentProcessId", FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId},
  {"GetLastError", FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError},
  {"SetLastError", FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError},
  {"GetCurrentThread", FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread},
  {"GetCurrentProcess", FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess},
  {"GetProcessHeap", FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap},
};

// Remaining kernel32/kernelbase exports that are pure integer leaves in Wine's ARM64EC build
// (no FP, no SP, no calls; each body must still pass VerifyArm64ECPureLeaf at registration).
constexpr const char* KernelDirect0ArgLeafExports[] = {
  "GetTickCount",
  "GetTickCount64",
  "FlsGetValue",
  "GetCurrentProcessorNumber",
};

// Pure leaves taking one pointer argument in x0 (protected by DirectCallECLeaf1Arg page-straddle guard).
constexpr const char* KernelDirect1ArgLeafExports[] = {
  "QueryPerformanceFrequency", "GetSystemTimeAsFileTime", "GetCurrentProcessorNumberEx",
  "QueryUnbiasedInterruptTime", "QueryInterruptTime",
};

// Standard ISO C / Win64 ABI CRT memory operations (x0=dst, x1=src/c, x2=len -> x8=dst).
constexpr const char* CrtMemMoveLeafExports[] = {
  "memcpy", "memmove",
};
constexpr const char* CrtMemSetLeafExports[] = {
  "memset",
};

// Bit-inspecting CRT float/double classification leaves (fmov Wd, Sn / Xd, Dn + pure integer).
// Each body is verified by VerifyArm64ECPureLeaf at registration time.
constexpr const char* CrtDirect0ArgLeafExports[] = {
  "_fdclass", "_dclass", "_ldclass", "_o__fdclass", "_o__dclass", "_o__ldclass",
  "_fdsign", "_dsign", "_ldsign", "_o__fdsign", "_o__dsign", "_o__ldsign",
  "_finite", "_finitef", "_o__finite", "_o__finitef",
  "_isnan", "_isnanf", "_o__isnan", "_o__isnanf",
};

// Standard ISO C single-precision CRT math leaves (stay in InSimulation == 1 with
// FPCR.AH|NEP intact; fall back to real CRT on special values, non-RN/DN/FZ16/trap FPCR,
// or suspend doorbell).
struct CrtMathLeafSpec {
  const char* Name;
  FEXCore::HLE::Arm64ECFastLeafKind Kind;
};
constexpr CrtMathLeafSpec CrtMathLeafExports[] = {
  {"fmodf", FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF},
  {"_o_fmodf", FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF},
  {"exp2f", FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F},
  {"_o_exp2f", FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F},
  {"expf", FEXCore::HLE::Arm64ECFastLeafKind::FastExpF},
  {"_o_expf", FEXCore::HLE::Arm64ECFastLeafKind::FastExpF},
  {"sinf", FEXCore::HLE::Arm64ECFastLeafKind::FastSinF},
  {"_o_sinf", FEXCore::HLE::Arm64ECFastLeafKind::FastSinF},
  {"cosf", FEXCore::HLE::Arm64ECFastLeafKind::FastCosF},
  {"_o_cosf", FEXCore::HLE::Arm64ECFastLeafKind::FastCosF},
  {"log2f", FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F},
  {"_o_log2f", FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F},
  {"atan2f", FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F},
  {"_o_atan2f", FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F},
};

struct KernelLeafModule {
  std::atomic<uint64_t> Base {};
  std::atomic<uint64_t> End {};
  std::atomic<bool> Done {};
};
// 0=kernelbase.dll, 1=kernel32.dll, 2=ucrtbase.dll, 3=msvcrt.dll, 4=vcruntime140.dll
std::array<KernelLeafModule, 5> KernelLeafModules {};

bool AsciiIEquals(const char* A, const char* B) {
  for (;; ++A, ++B) {
    const auto Lower = [](char C) {
      return (C >= 'A' && C <= 'Z') ? static_cast<char>(C - 'A' + 'a') : C;
    };
    if (Lower(*A) != Lower(*B)) {
      return false;
    }
    if (*A == '\0') {
      return true;
    }
  }
}

uintptr_t FindExportRVA(uintptr_t Base, const char* Name, bool* IsForwarder) {
  ULONG Size {};
  const auto* Exports = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(
    RtlImageDirectoryEntryToData(reinterpret_cast<HMODULE>(Base), true, IMAGE_DIRECTORY_ENTRY_EXPORT, &Size));
  if (!Exports || Exports->NumberOfNames == 0) {
    return 0;
  }
  const auto ExportDirRVA = reinterpret_cast<uintptr_t>(Exports) - Base;
  const auto* NameTable = reinterpret_cast<const uint32_t*>(Base + Exports->AddressOfNames);
  const auto* FunctionTable = reinterpret_cast<const uint32_t*>(Base + Exports->AddressOfFunctions);
  const auto* OrdinalTable = reinterpret_cast<const uint16_t*>(Base + Exports->AddressOfNameOrdinals);

  // PE/COFF export AddressOfNames is sorted lexicographically; binary search in O(log N).
  DWORD Lo = 0;
  DWORD Hi = Exports->NumberOfNames;
  while (Lo < Hi) {
    const DWORD Mid = Lo + ((Hi - Lo) >> 1);
    const int Cmp = strcmp(reinterpret_cast<const char*>(Base + NameTable[Mid]), Name);
    if (Cmp == 0) {
      if (OrdinalTable[Mid] >= Exports->NumberOfFunctions) {
        return 0;
      }
      const uintptr_t RVA = FunctionTable[OrdinalTable[Mid]];
      *IsForwarder = RVA >= ExportDirRVA && RVA < ExportDirRVA + Size;
      return RVA;
    }
    if (Cmp < 0) {
      Lo = Mid + 1;
    } else {
      Hi = Mid;
    }
  }
  return 0;
}

// Takes ThreadCreationMutex from JIT compile context. Never block on it there: the compiling thread holds
// CodeInvalidationMutex shared and a holder may be waiting for it exclusively. Holders' spans are short.
bool TryLockThreadCreationMutexFromJIT(std::unique_lock<std::recursive_mutex>& Lock) {
  for (int Try = 0; Try < 1000 && !Lock.try_lock(); ++Try) {
    YieldProcessor();
    if ((Try & 63) == 63) {
      ::SwitchToThread();
    }
  }
  return Lock.owns_lock();
}

void RegisterKernelFastQPCAtImageMapLocked(uintptr_t Base, const char* ModuleName) {
  const uint64_t FastQPCBit = 1ULL << FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC);
  if (WineQpcArm64InfoPtr.load(std::memory_order_acquire) == 0 ||
      (RevokedFastLeafMask.load(std::memory_order_acquire) & FastQPCBit) != 0) {
    return;
  }

  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Base), &Info, sizeof(Info)) || Info.Type != MEM_IMAGE ||
      reinterpret_cast<uintptr_t>(Info.AllocationBase) != Base) {
    return;
  }

  bool IsForwarder = false;
  const uintptr_t RVA = FindExportRVA(Base, "QueryPerformanceCounter", &IsForwarder);
  if (!RVA || IsForwarder) {
    return;
  }
  const uintptr_t FFS = Base + RVA;
  size_t FFSAvailBytes = 0;
  if (!IsPageExecuteRead(FFS, &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength) {
    return;
  }
  int32_t Rel32 {};
  std::memcpy(&Rel32, reinterpret_cast<const void*>(FFS + 10), sizeof(Rel32));
  const uintptr_t NativeEC = static_cast<uintptr_t>(static_cast<int64_t>(FFS + FastLeafFFSLength) + static_cast<int64_t>(Rel32));

  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeEC)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    if (FastLeafEntries[Cur - 1].FFSAddr == FFS && FastLeafEntries[Cur - 1].NativeECAddr == NativeEC) {
      return;
    }
  }

  if (RegisterFastLeafAtFFS(FFS, NativeEC, "QueryPerformanceCounter", FEXCore::HLE::Arm64ECFastLeafKind::FastQPC)) {
    LogMan::Msg::IFmt("FEX: Registered ARM64EC FastQPC in {} at image map", ModuleName);
  }
}

enum class KernelLeafRegistration { NotKernel, Registered, AlreadyDone, Deferred };

// Registers KernelDirectLeafExports for kernel32/kernelbase the first time the JIT classifies a
// native target inside one of them (both load after ProcessInit, so this cannot happen there).
// Runs only with ThreadCreationMutex held, so no protection change can be in flight and every later
// write to these pages goes through RevokeArm64ECFastLeavesInRangeLocked. The mutex is only tried:
// the caller compiles with CodeInvalidationMutex held shared and a mutex holder may be waiting for
// it exclusively. The holders' spans are short (one syscall), so retry for up to ~1 ms; if still
// busy, report Deferred so the block stays out of the DiskCache and a later compile registers.
KernelLeafRegistration TryRegisterKernelDirectLeaves(uint64_t NativeECAddress) {
  bool AllDone = true;
  for (const auto& Module : KernelLeafModules) {
    const bool Done = Module.Done.load(std::memory_order_acquire);
    AllDone = AllDone && Done;
    const auto Base = Module.Base.load(std::memory_order_acquire);
    if (Base && NativeECAddress >= Base && NativeECAddress < Module.End.load(std::memory_order_acquire) && Done) {
      return KernelLeafRegistration::AlreadyDone;
    }
  }
  if (AllDone) {
    return KernelLeafRegistration::NotKernel;
  }

  MEMORY_BASIC_INFORMATION Info {};
  if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress), &Info, sizeof(Info)) || Info.Type != MEM_IMAGE || !Info.AllocationBase) {
    return KernelLeafRegistration::NotKernel;
  }
  const auto Base = reinterpret_cast<uintptr_t>(Info.AllocationBase);

  ULONG Size {};
  const auto* Exports = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(
    RtlImageDirectoryEntryToData(reinterpret_cast<HMODULE>(Base), true, IMAGE_DIRECTORY_ENTRY_EXPORT, &Size));
  const auto* NtHeaders = RtlImageNtHeader(reinterpret_cast<HMODULE>(Base));
  if (!Exports || !Exports->Name || !NtHeaders) {
    return KernelLeafRegistration::NotKernel;
  }
  const char* ModuleName = reinterpret_cast<const char*>(Base + Exports->Name);
  size_t Slot {};
  bool IsKernelModule = false;
  bool IsCrtFloatModule = false;
  if (AsciiIEquals(ModuleName, "kernelbase.dll")) {
    Slot = 0;
    IsKernelModule = true;
  } else if (AsciiIEquals(ModuleName, "kernel32.dll")) {
    Slot = 1;
    IsKernelModule = true;
  } else if (AsciiIEquals(ModuleName, "ucrtbase.dll")) {
    Slot = 2;
    IsCrtFloatModule = true;
  } else if (AsciiIEquals(ModuleName, "msvcrt.dll")) {
    Slot = 3;
    IsCrtFloatModule = true;
  } else if (AsciiIEquals(ModuleName, "vcruntime140.dll")) {
    Slot = 4;
  } else {
    return KernelLeafRegistration::NotKernel;
  }
  auto& Module = KernelLeafModules[Slot];
  Module.End.store(Base + NtHeaders->OptionalHeader.SizeOfImage, std::memory_order_release);
  Module.Base.store(Base, std::memory_order_release);
  if (Module.Done.load(std::memory_order_acquire)) {
    return KernelLeafRegistration::AlreadyDone;
  }

  std::unique_lock Lock(ThreadCreationMutex, std::defer_lock);
  if (!TryLockThreadCreationMutexFromJIT(Lock)) {
    return KernelLeafRegistration::Deferred;
  }
  if (Module.Done.load(std::memory_order_acquire)) {
    return KernelLeafRegistration::AlreadyDone;
  }

  const auto RegisterKernelExport = [&](const char* Name, FEXCore::HLE::Arm64ECFastLeafKind Kind) -> bool {
    bool IsForwarder = false;
    const uintptr_t RVA = FindExportRVA(Base, Name, &IsForwarder);
    if (!RVA || IsForwarder) {
      return false;
    }
    const uintptr_t FFS = Base + RVA;
    size_t FFSAvailBytes = 0;
    if (!IsPageExecuteRead(FFS, &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength) {
      return false;
    }
    // Decode the jmp rel32 at the end of the 14-byte fast-forward sequence; RegisterFastLeafAtFFS
    // re-checks the whole sequence before trusting it.
    int32_t Rel32 {};
    std::memcpy(&Rel32, reinterpret_cast<const void*>(FFS + 10), sizeof(Rel32));
    const uintptr_t NativeEC = static_cast<uintptr_t>(static_cast<int64_t>(FFS + FastLeafFFSLength) + static_cast<int64_t>(Rel32));
    return RegisterFastLeafAtFFS(FFS, NativeEC, Name, Kind);
  };

  size_t Registered = 0;
  if (IsKernelModule) {
    for (const auto& Spec : KernelInlineTEBLeafExports) {
      if (RegisterKernelExport(Spec.Name, Spec.Kind) || RegisterKernelExport(Spec.Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg)) {
        ++Registered;
      }
    }
    for (const char* Name : KernelDirect0ArgLeafExports) {
      if (RegisterKernelExport(Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg)) {
        ++Registered;
      }
    }
    for (const char* Name : KernelDirect1ArgLeafExports) {
      if (RegisterKernelExport(Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg)) {
        ++Registered;
      }
    }
    if (RegisterKernelExport("TlsSetValue", FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue)) {
      ++Registered;
    }
    const uint64_t FastQPCBit = 1ULL << FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC);
    if (WineQpcArm64InfoPtr.load(std::memory_order_acquire) != 0 && (RevokedFastLeafMask.load(std::memory_order_acquire) & FastQPCBit) == 0 &&
        RegisterKernelExport("QueryPerformanceCounter", FEXCore::HLE::Arm64ECFastLeafKind::FastQPC)) {
      ++Registered;
    }
  } else {
    for (const char* Name : CrtMemMoveLeafExports) {
      if (RegisterKernelExport(Name, FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove)) {
        ++Registered;
      }
    }
    for (const char* Name : CrtMemSetLeafExports) {
      if (RegisterKernelExport(Name, FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet)) {
        ++Registered;
      }
    }
    if (IsCrtFloatModule) {
      for (const char* Name : CrtDirect0ArgLeafExports) {
        if (RegisterKernelExport(Name, FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg)) {
          ++Registered;
        }
      }
      for (const auto& Spec : CrtMathLeafExports) {
        if (RegisterKernelExport(Spec.Name, Spec.Kind)) {
          ++Registered;
        }
      }
    }
  }
  Module.Done.store(true, std::memory_order_release);
  LogMan::Msg::IFmt("FEX: Registered {} ARM64EC fast leaves in {}", Registered, ModuleName);
  return KernelLeafRegistration::Registered;
}

bool ReviveFastLeafEntryLocked(FastLeafEntry& Entry, bool Invalidate);

FEXCore::HLE::Arm64ECFastLeafKind ClassifyArm64ECFastLeaf(uint64_t NativeECAddress) {
  const auto Kind = LookupArm64ECFastLeaf(NativeECAddress);
  if (Kind != FEXCore::HLE::Arm64ECFastLeafKind::None) {
    return Kind;
  }

  // A revoked entry for this target (its page was made writable and later restored): this compile is the
  // recompile of its FFS block, so bring the entry back here if the code is unchanged. No invalidation in
  // this context (CodeInvalidationMutex is held shared); the block being compiled picks the leaf up.
  //
  // Whenever the target is a registered leaf but the block gets the slow ExitFunctionEC path (entry or kind
  // revoked, page still writable, mutex busy), keep the block out of the DiskCache: a cached slow FFS block
  // is found by guest code hash before any classification, so it would replace the fast leaf for every
  // later compile of that FFS, in this process and in every later one, even after the leaf is revived.
  FastLeafEntry* Matched = nullptr;
  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddress)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    auto& Entry = FastLeafEntries[Cur - 1];
    if (Entry.Unmapped.load(std::memory_order_acquire) || Entry.NativeECAddr != NativeECAddress) {
      continue;
    }
    Matched = &Entry;
    if (!Entry.Active.load(std::memory_order_acquire)) {
      break;
    }
  }
  if (!Matched) {
    switch (TryRegisterKernelDirectLeaves(NativeECAddress)) {
    case KernelLeafRegistration::Registered: return LookupArm64ECFastLeaf(NativeECAddress);
    case KernelLeafRegistration::Deferred: return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
    default: return FEXCore::HLE::Arm64ECFastLeafKind::None;
    }
  }

  if (Matched->NativeRevoked.load(std::memory_order_acquire)) {
    return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
  }

  if (UsesPerEntryFfsRevocation(Matched->Kind)) {
    const uint64_t KindBit = 1ULL << FEXCore::ToUnderlying(Matched->Kind);
    if ((RevokedFastLeafMask.load(std::memory_order_acquire) & KindBit) != 0) {
      return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
    }
    if (!Matched->Active.load(std::memory_order_acquire)) {
      std::unique_lock Lock(ThreadCreationMutex, std::defer_lock);
      if (!TryLockThreadCreationMutexFromJIT(Lock)) {
        return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
      }
      ReviveFastLeafEntryLocked(*Matched, false);
    }
    const auto Revived = LookupArm64ECFastLeaf(NativeECAddress);
    return Revived == FEXCore::HLE::Arm64ECFastLeafKind::None ? FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable : Revived;
  }

  // Stub fast-leaf kinds (e.g. FastQPC, which can register entries in ntdll, kernelbase, and kernel32)
  // stay masked in RevokedFastLeafMask until every entry of that kind is active again. If a sibling
  // entry was revoked (for example via a protection flip or FlushInstructionCache) and the guest only
  // calls this entry, try reviving all inactive siblings of the same kind so the kind mask can clear.
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  bool HasInactive = false;
  for (size_t i = 0; i < Count; ++i) {
    const auto& Other = FastLeafEntries[i];
    if (Other.Unmapped.load(std::memory_order_acquire) || Other.Kind != Matched->Kind) {
      continue;
    }
    if (Other.NativeRevoked.load(std::memory_order_acquire)) {
      return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
    }
    if (!Other.Active.load(std::memory_order_acquire)) {
      HasInactive = true;
    }
  }
  if (HasInactive) {
    std::unique_lock Lock(ThreadCreationMutex, std::defer_lock);
    if (!TryLockThreadCreationMutexFromJIT(Lock)) {
      return FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
    }
    const size_t LockedCount = FastLeafCount.load(std::memory_order_acquire);
    for (size_t i = 0; i < LockedCount; ++i) {
      auto& Other = FastLeafEntries[i];
      if (!Other.Unmapped.load(std::memory_order_acquire) && Other.Kind == Matched->Kind && !Other.Active.load(std::memory_order_acquire)) {
        if (!ReviveFastLeafEntryLocked(Other, false)) {
          break;
        }
      }
    }
  }
  const auto Revived = LookupArm64ECFastLeaf(NativeECAddress);
  return Revived == FEXCore::HLE::Arm64ECFastLeafKind::None ? FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable : Revived;
}

uint32_t LookupArm64ECFastLeafBodySize(uint64_t NativeECAddress) {
  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddress)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Entry = FastLeafEntries[Cur - 1];
    if (!Entry.Unmapped.load(std::memory_order_acquire) && Entry.NativeECAddr == NativeECAddress) {
      if (Entry.HopCount > 0) {
        return Entry.HopSiteBytes[0] ? Entry.HopSiteBytes[0] : 4U;
      }
      return Entry.CodeHashLen ? Entry.CodeHashLen : 4U;
    }
  }
  return 4U;
}

bool IsArm64ECFastLeafPermanentlyRevoked(uint64_t NativeECAddress) {
  const uint64_t Revoked = RevokedFastLeafMask.load(std::memory_order_acquire);
  for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddress)].load(std::memory_order_acquire); Cur != 0;
       Cur = FastLeafEntries[Cur - 1].NextInBucket) {
    const auto& Entry = FastLeafEntries[Cur - 1];
    if (Entry.Unmapped.load(std::memory_order_acquire) || Entry.NativeECAddr != NativeECAddress) {
      continue;
    }
    if (Entry.NativeRevoked.load(std::memory_order_acquire)) {
      return true;
    }
    if (UsesPerEntryFfsRevocation(Entry.Kind) && (Revoked & (1ULL << FEXCore::ToUnderlying(Entry.Kind))) != 0) {
      return true;
    }
  }
  return false;
}

void ApplyFastLeafPointersToFrame(FEXCore::Core::CpuStateFrame* Frame) {
  if (!Frame || !SignalDelegator) {
    return;
  }
  const auto& Addrs = SignalDelegator->GetConfig().Arm64ECFastLeaves;
  const uint64_t Revoked = RevokedFastLeafMask.load(std::memory_order_acquire);
  const auto IsRevoked = [&](FEXCore::HLE::Arm64ECFastLeafKind Kind) {
    return (Revoked & (1ULL << FEXCore::ToUnderlying(Kind))) != 0;
  };

  Frame->Pointers.WineQpcArm64Info =
    IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC) ? 0 : WineQpcArm64InfoPtr.load(std::memory_order_acquire);
  if (Addrs.LeafFallbackEC) {
    const bool RevokedDirect0 = IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg);
    const bool RevokedDirect1 = IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg);
    Frame->Pointers.DirectCallECLeaf0Arg = RevokedDirect0 ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeaf0Arg;
    Frame->Pointers.DirectCallECLeaf1Arg = RevokedDirect1 ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeaf1Arg;
    Frame->Pointers.FastLeafQPC =
      (IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC) || !Frame->Pointers.WineQpcArm64Info) ? Addrs.LeafFallbackEC : Addrs.FastLeafQPC;
    Frame->Pointers.FastLeafEnterCS =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS) ? Addrs.LeafFallbackEC : Addrs.FastLeafEnterCS;
    Frame->Pointers.FastLeafLeaveCS =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS) ? Addrs.LeafFallbackEC : Addrs.FastLeafLeaveCS;
    Frame->Pointers.FastLeafAcquireSRWEx =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx) ? Addrs.LeafFallbackEC : Addrs.FastLeafAcquireSRWEx;
    Frame->Pointers.FastLeafAcquireSRWSh =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh) ? Addrs.LeafFallbackEC : Addrs.FastLeafAcquireSRWSh;
    Frame->Pointers.FastLeafReleaseSRWSh =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh) ? Addrs.LeafFallbackEC : Addrs.FastLeafReleaseSRWSh;
    Frame->Pointers.FastLeafReleaseSRWEx =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx) ? Addrs.LeafFallbackEC : Addrs.FastLeafReleaseSRWEx;
    if (Frame->Thread) {
      const bool RevokedDirectSafe = IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe);
      const bool RevokedDirectWriteX0 = IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0);
      const bool RevokedDirectWriteX1 = IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1);
      Frame->Thread->FastLeafTlsSetValue =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue) ? Addrs.LeafFallbackEC : Addrs.FastLeafTlsSetValue;
      Frame->Thread->FastLeafMemMove =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove) ? Addrs.LeafFallbackEC : Addrs.FastLeafMemMove;
      Frame->Thread->FastLeafMemSet =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet) ? Addrs.LeafFallbackEC : Addrs.FastLeafMemSet;
      Frame->Thread->FastLeafFmodF =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF) ? Addrs.LeafFallbackEC : Addrs.FastLeafFmodF;
      Frame->Thread->FastLeafExp2F =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F) ? Addrs.LeafFallbackEC : Addrs.FastLeafExp2F;
      Frame->Thread->FastLeafExpF =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastExpF) ? Addrs.LeafFallbackEC : Addrs.FastLeafExpF;
      Frame->Thread->FastLeafSinF =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastSinF) ? Addrs.LeafFallbackEC : Addrs.FastLeafSinF;
      Frame->Thread->FastLeafCosF =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastCosF) ? Addrs.LeafFallbackEC : Addrs.FastLeafCosF;
      Frame->Thread->FastLeafLog2F =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F) ? Addrs.LeafFallbackEC : Addrs.FastLeafLog2F;
      Frame->Thread->FastLeafAtan2F =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F) ? Addrs.LeafFallbackEC : Addrs.FastLeafAtan2F;
      const uint64_t DirectFallback = Addrs.DirectLeafFallbackEC ? Addrs.DirectLeafFallbackEC : Addrs.LeafFallbackEC;
      Frame->Thread->DirectCallECLeaf0ArgDirect = RevokedDirect0 ? DirectFallback : Addrs.DirectCallECLeaf0ArgDirect;
      Frame->Thread->DirectCallECLeaf1ArgDirect = RevokedDirect1 ? DirectFallback : Addrs.DirectCallECLeaf1ArgDirect;
      Frame->Thread->DirectCallECLeafSafe = RevokedDirectSafe ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeafSafe;
      Frame->Thread->DirectCallECLeafWriteX0 = RevokedDirectWriteX0 ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeafWriteX0;
      Frame->Thread->DirectCallECLeafWriteX1 = RevokedDirectWriteX1 ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeafWriteX1;
      Frame->Thread->DirectCallECLeafSafeDirect = RevokedDirectSafe ? DirectFallback : Addrs.DirectCallECLeafSafeDirect;
      Frame->Thread->DirectCallECLeafWriteX0Direct = RevokedDirectWriteX0 ? DirectFallback : Addrs.DirectCallECLeafWriteX0Direct;
      Frame->Thread->DirectCallECLeafWriteX1Direct = RevokedDirectWriteX1 ? DirectFallback : Addrs.DirectCallECLeafWriteX1Direct;
      Frame->Thread->FastLeafTlsGetValue =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue) ? Addrs.LeafFallbackEC : Addrs.FastLeafTlsGetValue;
      Frame->Thread->FastLeafGetCurrentThreadId =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetCurrentThreadId;
      Frame->Thread->FastLeafGetCurrentProcessId =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetCurrentProcessId;
      Frame->Thread->FastLeafGetLastError =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetLastError;
      Frame->Thread->FastLeafSetLastError =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError) ? Addrs.LeafFallbackEC : Addrs.FastLeafSetLastError;
      Frame->Thread->FastLeafGetCurrentThread =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetCurrentThread;
      Frame->Thread->FastLeafGetCurrentProcess =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetCurrentProcess;
      Frame->Thread->FastLeafGetProcessHeap =
        IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap) ? Addrs.LeafFallbackEC : Addrs.FastLeafGetProcessHeap;
    }
  }
}

void RevokeArm64ECFastLeavesInRangeLocked(uint64_t Address, uint64_t Size) {
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  if (Count == 0 || Size == 0 || !MayOverlapFastLeafAllPagesLocked(Address, Size)) {
    return;
  }

  bool AnyRevoked = false;
  bool NeedFullCodeDrop = false;

  for (size_t i = 0; i < Count; ++i) {
    auto& Entry = FastLeafEntries[i];
    if (Entry.Unmapped.load(std::memory_order_acquire)) {
      continue;
    }
    const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
    const auto Match =
      FEXCore::MatchArm64ECFastLeafRanges(Entry.FFSAddr, Entry.NativeECAddr, ResolvedAddr, Entry.CodeHashLen ? Entry.CodeHashLen : 4U,
                                          Entry.HopCount, Entry.HopTargetAddr, Entry.IatSlotAddr, Entry.HopSiteBytes, Address, Size,
                                          FEXCore::Utils::FEX_PAGE_SIZE, Entry.TargetFfsAddr, Entry.IcallHelperAddr, Entry.IcallCheckSlotAddr);
    if (!Match.AnyHit()) {
      continue;
    }

    const bool NativeHit = Match.AnyNativeOrHopHit();
    const bool HasFFS = Entry.FFSAddr != 0;
    const bool WasActive = Entry.Active.load(std::memory_order_acquire);
    const bool NewNativeRevoke = NativeHit && !Entry.NativeRevoked.load(std::memory_order_acquire);
    if (!WasActive && !NewNativeRevoke) {
      continue;
    }

    const bool WasInactiveRevocable = IsEntryInactiveRevocableLocked(Entry);
    if (WasActive) {
      Entry.Active.store(false, std::memory_order_release);
    }
    // A change that only touches the FFS page (SCP:SL flips two ntdll .hexpthk pages to writable and back
    // without changing a byte) cannot change what the fast path does: the leaf never runs the FFS, and an
    // FFS rewrite is caught by the normal x64 code invalidation (every inline/direct-IAT caller collapsed
    // through this FFS also records the FFS page in its CodePages). So Direct and inline TEB/TLS leaves
    // revoke per-entry without setting the kind mask or triggering a global JIT drop, and may be revived
    // on their own (ReviveFastLeafEntryLocked); other stub kinds keep their kind mask. A change to the
    // native body, hop wrapper, or IAT page stays kind-wide and permanent (and triggers a global JIT drop
    // for inline TEB/TLS leaves), even if the entry was already inactive from an overlapping FFS revoke.
    if (NewNativeRevoke) {
      Entry.NativeRevoked.store(true, std::memory_order_release);
    }
    const bool NowInactiveRevocable = IsEntryInactiveRevocableLocked(Entry);
    if (!WasInactiveRevocable && NowInactiveRevocable) {
      ++InactiveRevocableFastLeafCount;
    } else if (WasInactiveRevocable && !NowInactiveRevocable && InactiveRevocableFastLeafCount > 0) {
      --InactiveRevocableFastLeafCount;
    }
    if (NewNativeRevoke || (WasActive && !UsesPerEntryFfsRevocation(Entry.Kind))) {
      RevokedFastLeafMask.fetch_or(1ULL << FEXCore::ToUnderlying(Entry.Kind), std::memory_order_release);
      AnyRevoked = true;
    }
    // Inline TEB/TLS leaves do not load a revocable pointer on their hot path; drop JIT blocks
    // globally whenever native/hop/IAT code is modified (or no FFS page exists) so all inline
    // callers recompile.
    if (FEXCore::HLE::IsArm64ECInlineTEBLeafKind(Entry.Kind) && (NewNativeRevoke || !HasFFS)) {
      NeedFullCodeDrop = true;
    }
    if (InvalidationTracker && !NeedFullCodeDrop) {
      if (HasFFS) {
        const PageInterval FFSRange = PageIntervalFor(Entry.FFSAddr, FastLeafFFSLength);
        InvalidationTracker->InvalidateAlignedInterval(FFSRange.Start, FFSRange.End - FFSRange.Start, false);
      }
      const PageInterval WrapperRange =
        PageIntervalFor(Entry.NativeECAddr, Entry.HopCount ? Entry.HopSiteBytes[0] : (Entry.CodeHashLen ? Entry.CodeHashLen : 4U));
      InvalidationTracker->InvalidateAlignedInterval(WrapperRange.Start, WrapperRange.End - WrapperRange.Start, false);
      if (Entry.HopCount > 0) {
        for (uint8_t h = 0; h + 1 < Entry.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
          if (Entry.HopTargetAddr[h] != 0) {
            const PageInterval HopRange = PageIntervalFor(Entry.HopTargetAddr[h], Entry.HopSiteBytes[h + 1] ? Entry.HopSiteBytes[h + 1] : 4U);
            InvalidationTracker->InvalidateAlignedInterval(HopRange.Start, HopRange.End - HopRange.Start, false);
          }
        }
        if (Entry.IcallHelperAddr != 0) {
          const PageInterval HelperRange = PageIntervalFor(Entry.IcallHelperAddr, 28);
          InvalidationTracker->InvalidateAlignedInterval(HelperRange.Start, HelperRange.End - HelperRange.Start, false);
        }
        if (Entry.TargetFfsAddr != 0) {
          const PageInterval TargetFfsRange = PageIntervalFor(Entry.TargetFfsAddr, FastLeafFFSLength);
          InvalidationTracker->InvalidateAlignedInterval(TargetFfsRange.Start, TargetFfsRange.End - TargetFfsRange.Start, false);
        }
        const PageInterval ResolvedRange = PageIntervalFor(ResolvedAddr, Entry.CodeHashLen ? Entry.CodeHashLen : 4U);
        InvalidationTracker->InvalidateAlignedInterval(ResolvedRange.Start, ResolvedRange.End - ResolvedRange.Start, false);
      }
    }
  }

  if (AnyRevoked) {
    for (auto& [TID, Thread] : Threads) {
      ApplyFastLeafPointersToFrame(Thread->CurrentFrame);
    }
  }

  if (NeedFullCodeDrop && InvalidationTracker) {
    InvalidationTracker->InvalidateAlignedInterval(0, 0, false);
  }
}

// The counterpart of RevokeArm64ECFastLeavesInRangeLocked: once the pages of a revoked entry are
// execute-read / read-only again and its FFS, hops, IAT slots, and native body hash to the
// registration value, the code is the code that was verified, so the entry goes back in. Its FFS
// page is invalidated so the block that was compiled with the slow ExitFunctionEC path in the
// meantime is recompiled with the fast leaf. Caller holds ThreadCreationMutex.
bool ReviveFastLeafEntryLocked(FastLeafEntry& Entry, bool Invalidate) {
  if (Entry.Unmapped.load(std::memory_order_acquire) || Entry.Active.load(std::memory_order_acquire) || Entry.FFSAddr == 0 ||
      !Entry.CodeHashLen || Entry.NativeRevoked.load(std::memory_order_acquire)) {
    return false;
  }
  const uint64_t KindBit = 1ULL << FEXCore::ToUnderlying(Entry.Kind);
  if (UsesPerEntryFfsRevocation(Entry.Kind) && (RevokedFastLeafMask.load(std::memory_order_acquire) & KindBit) != 0) {
    return false;
  }
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  if (!UsesPerEntryFfsRevocation(Entry.Kind)) {
    for (size_t i = 0; i < Count; ++i) {
      const auto& Other = FastLeafEntries[i];
      if (!Other.Unmapped.load(std::memory_order_acquire) && Other.Kind == Entry.Kind && Other.NativeRevoked.load(std::memory_order_acquire)) {
        return false;
      }
    }
  }
  const auto Chain = MakeHopChainFromEntry(Entry);
  size_t FFSAvailBytes = 0;
  size_t ResolvedAvailBytes = 0;
  if (!IsImagePageExecuteRead(static_cast<uintptr_t>(Entry.FFSAddr), &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength ||
      !IsImagePageExecuteRead(static_cast<uintptr_t>(Chain.ResolvedAddr), &ResolvedAvailBytes) || ResolvedAvailBytes < Entry.CodeHashLen) {
    return false;
  }
  uint64_t CurSite = Chain.EntryAddr;
  for (uint8_t h = 0; h < Chain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
    size_t SiteAvail = 0;
    if (!IsImagePageExecuteRead(static_cast<uintptr_t>(CurSite), &SiteAvail) || SiteAvail < Chain.HopSiteBytes[h]) {
      return false;
    }
    if (Chain.IatSlotAddr[h] != 0) {
      size_t IatAvail = 0;
      if (!IsImagePageReadOnly(static_cast<uintptr_t>(Chain.IatSlotAddr[h]), &IatAvail) || IatAvail < sizeof(uint64_t)) {
        return false;
      }
    }
    CurSite = Chain.HopTargetAddr[h];
  }
  if (Chain.IcallHelperAddr != 0) {
    size_t HelperAvail = 0;
    uintptr_t HelperAllocBase = 0;
    if (!IsImagePageExecuteRead(static_cast<uintptr_t>(Chain.IcallHelperAddr), &HelperAvail, &HelperAllocBase) || HelperAvail < 28) {
      return false;
    }
    if (Chain.IcallCheckSlotAddr != 0 && !IsValidIcallCheckSlot(HelperAllocBase, Chain.IcallCheckSlotAddr)) {
      return false;
    }
  } else if (Chain.IcallCheckSlotAddr != 0) {
    return false;
  }
  if (Chain.TargetFfsAddr != 0) {
    size_t TargetFfsAvail = 0;
    if (!IsImagePageExecuteRead(static_cast<uintptr_t>(Chain.TargetFfsAddr), &TargetFfsAvail) || TargetFfsAvail < FastLeafFFSLength) {
      return false;
    }
  }
  if (HashLeafCode(Entry.FFSAddr, Chain, Entry.CodeHashLen) != Entry.CodeHash) {
    return false;
  }
  Entry.Active.store(true, std::memory_order_release);
  if (InactiveRevocableFastLeafCount > 0) {
    --InactiveRevocableFastLeafCount;
  }
  bool KindRestored = UsesPerEntryFfsRevocation(Entry.Kind);
  if (!UsesPerEntryFfsRevocation(Entry.Kind)) {
    bool AllActive = true;
    for (size_t i = 0; i < Count; ++i) {
      const auto& Other = FastLeafEntries[i];
      if (!Other.Unmapped.load(std::memory_order_acquire) && Other.Kind == Entry.Kind && !Other.Active.load(std::memory_order_acquire)) {
        AllActive = false;
        break;
      }
    }
    if (AllActive) {
      RevokedFastLeafMask.fetch_and(~KindBit, std::memory_order_release);
      for (auto& [TID, Thread] : Threads) {
        ApplyFastLeafPointersToFrame(Thread->CurrentFrame);
      }
      KindRestored = true;
    }
  }
  if (Invalidate && InvalidationTracker && KindRestored) {
    if (UsesPerEntryFfsRevocation(Entry.Kind)) {
      const PageInterval FFSRange = PageIntervalFor(Entry.FFSAddr, FastLeafFFSLength);
      InvalidationTracker->InvalidateAlignedInterval(FFSRange.Start, FFSRange.End - FFSRange.Start, false);
    } else {
      for (size_t i = 0; i < Count; ++i) {
        const auto& Other = FastLeafEntries[i];
        if (!Other.Unmapped.load(std::memory_order_acquire) && Other.Kind == Entry.Kind && Other.FFSAddr != 0) {
          const PageInterval FFSRange = PageIntervalFor(Other.FFSAddr, FastLeafFFSLength);
          InvalidationTracker->InvalidateAlignedInterval(FFSRange.Start, FFSRange.End - FFSRange.Start, false);
        }
      }
    }
  }
  return true;
}

void ReviveArm64ECFastLeavesInRangeLocked(uint64_t Address, uint64_t Size) {
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  if (Count == 0 || Size == 0 || InactiveRevocableFastLeafCount == 0 || !MayOverlapFastLeafAllPagesLocked(Address, Size)) {
    return;
  }
  uint64_t TouchedStubKindMask = 0;
  for (size_t i = 0; i < Count; ++i) {
    auto& Entry = FastLeafEntries[i];
    if (Entry.Unmapped.load(std::memory_order_acquire) || Entry.FFSAddr == 0) {
      continue;
    }
    const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
    const auto Match =
      FEXCore::MatchArm64ECFastLeafRanges(Entry.FFSAddr, Entry.NativeECAddr, ResolvedAddr, Entry.CodeHashLen ? Entry.CodeHashLen : 4U,
                                          Entry.HopCount, Entry.HopTargetAddr, Entry.IatSlotAddr, Entry.HopSiteBytes, Address, Size,
                                          FEXCore::Utils::FEX_PAGE_SIZE, Entry.TargetFfsAddr, Entry.IcallHelperAddr, Entry.IcallCheckSlotAddr);
    if (Match.AnyHit()) {
      ReviveFastLeafEntryLocked(Entry, true);
      if (!UsesPerEntryFfsRevocation(Entry.Kind)) {
        TouchedStubKindMask |= 1ULL << FEXCore::ToUnderlying(Entry.Kind);
      }
    }
  }
  const uint64_t StillMasked = TouchedStubKindMask & RevokedFastLeafMask.load(std::memory_order_acquire);
  if (StillMasked != 0) {
    for (size_t i = 0; i < Count; ++i) {
      auto& Entry = FastLeafEntries[i];
      if (!Entry.Unmapped.load(std::memory_order_acquire) && !UsesPerEntryFfsRevocation(Entry.Kind) &&
          (StillMasked & (1ULL << FEXCore::ToUnderlying(Entry.Kind))) != 0 && !Entry.Active.load(std::memory_order_acquire)) {
        ReviveFastLeafEntryLocked(Entry, true);
      }
    }
  }
}
} // namespace

namespace Exception {
static std::optional<FEX::Windows::TSOHandlerConfig> HandlerConfig;
static uintptr_t KiUserExceptionDispatcher;

struct alignas(16) KiUserExceptionDispatcherStackLayout {
  ARM64_NT_CONTEXT Context;
  uint64_t Pad[4]; // Only present on newer Windows versions, likely for SVE.
  EXCEPTION_RECORD Rec;
  uint64_t Align;
  uint64_t Redzone[2];
};

// Wine's ARM64 KiUserExceptionDispatcher stack layout (dlls/ntdll/unix/signal_arm64.c).
struct alignas(16) WineExcStackLayout {
  ARM64_NT_CONTEXT Context;
  CONTEXT_EX ContextEx;
  EXCEPTION_RECORD Rec;
  uint64_t Align;
  uint64_t Sp;
  uint64_t Pc;
  uint64_t Redzone[2];
};
static_assert(offsetof(WineExcStackLayout, ContextEx) == FEX::Windows::ARM64EC::WineExcStackContextExOffset);
static_assert(offsetof(WineExcStackLayout, Rec) == FEX::Windows::ARM64EC::WineExcStackRecOffset);
static_assert(offsetof(WineExcStackLayout, Sp) == FEX::Windows::ARM64EC::WineExcStackSpOffset);
static_assert(offsetof(WineExcStackLayout, Pc) == FEX::Windows::ARM64EC::WineExcStackPcOffset);
static_assert(offsetof(WineExcStackLayout, Redzone) == FEX::Windows::ARM64EC::WineExcStackRedzoneOffset);
static_assert(sizeof(WineExcStackLayout) == FEX::Windows::ARM64EC::WineExcStackLayoutSize);

static bool HandleUnalignedAccess(const ThreadCPUArea CPUArea, ARM64_NT_CONTEXT& Context, bool IsJIT) {
  auto Thread = CPUArea.ThreadState();
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSIGBUSCount, 1);
  FEXCore::ArchHelpers::Arm64::EmulatedAtomicState AtomicState;
  const auto Result = FEXCore::ArchHelpers::Arm64::HandleUnalignedAccess(Thread, HandlerConfig->GetUnalignedHandlerType(), Context.Pc,
                                                                         &Context.X0, AtomicState, IsJIT);
  Context.Pc += Result.value_or(0);
  return Result.has_value();
}

static void LoadStateFromECContext(FEXCore::Core::InternalThreadState* Thread, CONTEXT& Context) {
  auto& State = Thread->CurrentFrame->State;

  if ((Context.ContextFlags & CONTEXT_INTEGER) == CONTEXT_INTEGER) {
    // General register state
    State.gregs[FEXCore::X86State::REG_RAX] = Context.Rax;
    State.gregs[FEXCore::X86State::REG_RCX] = Context.Rcx;
    State.gregs[FEXCore::X86State::REG_RDX] = Context.Rdx;
    State.gregs[FEXCore::X86State::REG_RBX] = Context.Rbx;

    State.gregs[FEXCore::X86State::REG_RSI] = Context.Rsi;
    State.gregs[FEXCore::X86State::REG_RDI] = Context.Rdi;
    State.gregs[FEXCore::X86State::REG_R8] = Context.R8;
    State.gregs[FEXCore::X86State::REG_R9] = Context.R9;
    State.gregs[FEXCore::X86State::REG_R10] = Context.R10;
    State.gregs[FEXCore::X86State::REG_R11] = Context.R11;
    State.gregs[FEXCore::X86State::REG_R12] = Context.R12;
    State.gregs[FEXCore::X86State::REG_R13] = Context.R13;
    State.gregs[FEXCore::X86State::REG_R14] = Context.R14;
    State.gregs[FEXCore::X86State::REG_R15] = Context.R15;
  }

  if ((Context.ContextFlags & CONTEXT_CONTROL) == CONTEXT_CONTROL) {
    State.rip = Context.Rip;
    State.gregs[FEXCore::X86State::REG_RSP] = Context.Rsp;
    State.gregs[FEXCore::X86State::REG_RBP] = Context.Rbp;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, Context.EFlags);
  }

  if ((Context.ContextFlags & CONTEXT_SEGMENTS) == CONTEXT_SEGMENTS) {
    const uint16_t GsIdx = static_cast<uint16_t>(Context.SegGs & 0xffff);
    State.es_idx = Context.SegEs & 0xffff;
    State.cs_idx = Context.SegCs & 0xffff;
    State.ss_idx = Context.SegSs & 0xffff;
    State.ds_idx = Context.SegDs & 0xffff;
    State.fs_idx = Context.SegFs & 0xffff;
    State.gs_idx = GsIdx;

    // The TEB is the only populated GDT entry by default; cache (TEB, GsIdx) per thread so
    // repeated SyncThreadContext entries skip redundant GDT descriptor bit-packing writes.
    const auto TEB = reinterpret_cast<uint64_t>(NtCurrentTeb());
    auto* FrontendData = GetFrontendThreadData(Thread);
    if (!FrontendData || !FrontendData->GsGdtInitialized || FrontendData->CachedGsIdx != GsIdx || FrontendData->CachedTeb != TEB) {
      auto GDT = State.GetSegmentFromIndex(State, GsIdx);
      State.SetGDTBase(GDT, TEB);
      State.SetGDTLimit(GDT, 0xF'FFFFU);
      if (FrontendData) {
        FrontendData->CachedTeb = TEB;
        FrontendData->CachedGsIdx = GsIdx;
        FrontendData->GsGdtInitialized = true;
      }
    }
    State.gs_cached = TEB;
    State.fs_cached = 0;
    State.es_cached = 0;
    State.cs_cached = 0;
    State.ss_cached = 0;
    State.ds_cached = 0;
  }

  if ((Context.ContextFlags & CONTEXT_FLOATING_POINT) == CONTEXT_FLOATING_POINT) {
    // Floating-point register state
    if ((Context.ContextFlags & CONTEXT_XSTATE) == CONTEXT_XSTATE) {
      const auto* Ymm = RtlLocateExtendedFeature(reinterpret_cast<CONTEXT_EX*>(&Context + 1), XSTATE_AVX, nullptr);
      CTX->SetXMMRegistersFromState(Thread, reinterpret_cast<const __uint128_t*>(Context.FltSave.XmmRegisters),
                                    reinterpret_cast<const __uint128_t*>(Ymm));
    } else {
      CTX->SetXMMRegistersFromState(Thread, reinterpret_cast<const __uint128_t*>(Context.FltSave.XmmRegisters), nullptr);
    }
    memcpy(State.mm, Context.FltSave.FloatRegisters, sizeof(State.mm));

    State.FCW = Context.FltSave.ControlWord;
    State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = Context.FltSave.StatusWord & 1;
    State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (Context.FltSave.StatusWord >> 8) & 1;
    State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = (Context.FltSave.StatusWord >> 9) & 1;
    State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = (Context.FltSave.StatusWord >> 10) & 1;
    State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (Context.FltSave.StatusWord >> 14) & 1;
    State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = (Context.FltSave.StatusWord >> 11) & 0b111;
    State.AbridgedFTW = Context.FltSave.TagWord;
  }

  // TODO: These are super incorrect for debug registers.
  if constexpr (false) {
    if ((Context.ContextFlags & CONTEXT_DEBUG_REGISTERS) == CONTEXT_DEBUG_REGISTERS) {
      // If any of the debug register state changed then we need to invalidate.
      const bool Dr0Changed = (Context.Dr0 != State.Dr[0]) || ((Context.Dr7 ^ State.Dr7) & ((0b1111 << 16) | (0b11 << 0)));
      const bool Dr1Changed = (Context.Dr1 != State.Dr[1]) || ((Context.Dr7 ^ State.Dr7) & ((0b1111 << 20) | (0b11 << 2)));
      const bool Dr2Changed = (Context.Dr2 != State.Dr[2]) || ((Context.Dr7 ^ State.Dr7) & ((0b1111 << 24) | (0b11 << 4)));
      const bool Dr3Changed = (Context.Dr3 != State.Dr[3]) || ((Context.Dr7 ^ State.Dr7) & ((0b1111 << 28) | (0b11 << 6)));

      if (Dr0Changed || Dr1Changed || Dr2Changed || Dr3Changed) {
        std::scoped_lock Lock(ThreadCreationMutex);
        // Need to clear both context and state addresses if changed.
        // Only if the BP type was instruction class.
        if (Dr0Changed) {
          if (Context.Dr0 && ((Context.Dr7 >> 16) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(Context.Dr0, 8, false);
          }

          if (State.Dr[0] && ((State.Dr7 >> 16) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[0], 8, false);
          }
        }
        if (Dr1Changed) {
          if (Context.Dr1 && ((Context.Dr7 >> 20) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(Context.Dr1, 8, false);
          }

          if (State.Dr[1] && ((State.Dr7 >> 20) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[1], 8, false);
          }
        }
        if (Dr2Changed) {
          if (Context.Dr2 && ((Context.Dr7 >> 24) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(Context.Dr2, 8, false);
          }

          if (State.Dr[2] && ((State.Dr7 >> 24) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[2], 8, false);
          }
        }
        if (Dr3Changed) {
          if (Context.Dr3 && ((Context.Dr7 >> 28) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(Context.Dr3, 8, false);
          }

          if (State.Dr[3] && ((State.Dr7 >> 28) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[3], 8, false);
          }
        }
      }

      // Update context now that we have invalidated.
      State.Dr[0] = Context.Dr0;
      State.Dr[1] = Context.Dr1;
      State.Dr[2] = Context.Dr2;
      State.Dr[3] = Context.Dr3;
      State.Dr6 = Context.Dr6;
      State.Dr7 = Context.Dr7;
    }
  }
}

static void ReconstructThreadState(FEXCore::Core::InternalThreadState* Thread, ARM64_NT_CONTEXT& Context,
                                   std::optional<uint64_t> CachedRestoredRIP = std::nullopt) {
  const auto& Config = SignalDelegator->GetConfig();
  auto& State = Thread->CurrentFrame->State;

  State.rip = CachedRestoredRIP ? *CachedRestoredRIP : CTX->RestoreRIPFromHostPC(Thread, Context.Pc);
  Context.Fpcr = CTX->RestoreFPCRFromHostPC(Thread, Context.Pc, Context.Fpcr);

  // Spill all SRA GPRs
  for (size_t i = 0; i < Config.SRAGPRCount; i++) {
    State.gregs[i] = Context.X[Config.SRAGPRMapping[i]];
  }

  // Spill all SRA FPRs
  for (size_t i = 0; i < Config.SRAFPRCount; i++) {
    memcpy(State.xmm.sse.data[i], &Context.V[Config.SRAFPRMapping[i]], sizeof(__uint128_t));
  }
  CTX->SpillPinnedVectorState(Thread, Context.Pc, reinterpret_cast<const __uint128_t*>(&Context.V[0]));

  // Spill EFlags
  uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, Context.Pc, Context.X, Context.Cpsr);
  CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);

  // TODO: These are super incorrect for debug registers.
  if constexpr (false) {
    State.Dr[0] = Context.Bvr[0];
    State.Dr[1] = Context.Bvr[1];
    State.Dr[2] = Context.Bvr[2];
    State.Dr[3] = Context.Bvr[3];
    State.Dr6 = Context.Bcr[0];
    State.Dr7 = Context.Bcr[1];
  }
}

// Reconstructs an x64 context from the input thread's state, packed into a regular ARM64 context following the ARM64EC register mapping
static void StoreStateToPackedECContext(FEXCore::Core::InternalThreadState* Thread, uint32_t FPCR, uint32_t FPSR, ARM64_NT_CONTEXT& ECContext) {
  // Every byte in [0x000, offsetof(Bcr)) is overwritten below (including V[16..31] when HostSupportsAVX),
  // so avoid zero-filling 792 bytes that are immediately overwritten on every exception/syscall.
  static_assert(offsetof(ARM64_NT_CONTEXT, ContextFlags) == 0x000);
  static_assert(offsetof(ARM64_NT_CONTEXT, Cpsr) == 0x004);
  static_assert(offsetof(ARM64_NT_CONTEXT, X) == 0x008);
  static_assert(offsetof(ARM64_NT_CONTEXT, Sp) == 0x100);
  static_assert(offsetof(ARM64_NT_CONTEXT, Pc) == 0x108);
  static_assert(offsetof(ARM64_NT_CONTEXT, V) == 0x110);
  static_assert(offsetof(ARM64_NT_CONTEXT, Fpcr) == 0x310);
  static_assert(offsetof(ARM64_NT_CONTEXT, Fpsr) == 0x314);
  static_assert(offsetof(ARM64_NT_CONTEXT, Bcr) == 0x318);
  static_assert(sizeof(ARM64_NT_CONTEXT) == 0x390);

  ECContext.ContextFlags = CONTEXT_ARM64_FULL;

  auto& State = Thread->CurrentFrame->State;

  ECContext.X8 = State.gregs[FEXCore::X86State::REG_RAX];
  ECContext.X0 = State.gregs[FEXCore::X86State::REG_RCX];
  ECContext.X1 = State.gregs[FEXCore::X86State::REG_RDX];
  ECContext.X27 = State.gregs[FEXCore::X86State::REG_RBX];
  ECContext.Sp = State.gregs[FEXCore::X86State::REG_RSP];
  ECContext.Fp = State.gregs[FEXCore::X86State::REG_RBP];
  ECContext.X25 = State.gregs[FEXCore::X86State::REG_RSI];
  ECContext.X26 = State.gregs[FEXCore::X86State::REG_RDI];
  ECContext.X2 = State.gregs[FEXCore::X86State::REG_R8];
  ECContext.X3 = State.gregs[FEXCore::X86State::REG_R9];
  ECContext.X4 = State.gregs[FEXCore::X86State::REG_R10];
  ECContext.X5 = State.gregs[FEXCore::X86State::REG_R11];
  ECContext.X19 = State.gregs[FEXCore::X86State::REG_R12];
  ECContext.X20 = State.gregs[FEXCore::X86State::REG_R13];
  ECContext.X21 = State.gregs[FEXCore::X86State::REG_R14];
  ECContext.X22 = State.gregs[FEXCore::X86State::REG_R15];

  ECContext.Pc = State.rip;

  CTX->ReconstructXMMRegisters(Thread, reinterpret_cast<__uint128_t*>(&ECContext.V[0]),
                               HostSupportsAVX ? reinterpret_cast<__uint128_t*>(&ECContext.V[16]) : nullptr);
  if (!HostSupportsAVX) {
    memset(&ECContext.V[16], 0, sizeof(ECContext.V) / 2);
  }

  ECContext.Lr = State.mm[0][0];
  ECContext.X6 = State.mm[1][0];
  ECContext.X7 = State.mm[2][0];
  ECContext.X9 = State.mm[3][0];
  ECContext.X16 = (State.mm[3][1] & 0xffff) << 48 | (State.mm[2][1] & 0xffff) << 32 | (State.mm[1][1] & 0xffff) << 16 | (State.mm[0][1] & 0xffff);
  ECContext.X10 = State.mm[4][0];
  ECContext.X11 = State.mm[5][0];
  ECContext.X12 = State.mm[6][0];
  ECContext.X15 = State.mm[7][0];
  ECContext.X17 = (State.mm[7][1] & 0xffff) << 48 | (State.mm[6][1] & 0xffff) << 32 | (State.mm[5][1] & 0xffff) << 16 | (State.mm[4][1] & 0xffff);

  // Zero all disallowed registers
  ECContext.X13 = 0;
  ECContext.X14 = 0;
  ECContext.X18 = 0;
  ECContext.X23 = 0;
  ECContext.X24 = 0;
  ECContext.X28 = 0;

  // NZCV+SS will be converted into EFlags by ntdll, the rest are lost during exception handling.
  // See HandleGuestException
  uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
  ECContext.Cpsr = 0;
  ECContext.Cpsr |= (EFlags & (1U << FEXCore::X86State::RFLAG_TF_RAW_LOC)) ? (1U << 21) : 0;
  ECContext.Cpsr |= (EFlags & (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC)) ? (1U << 28) : 0;
  ECContext.Cpsr |= (EFlags & (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC)) ? (1U << 29) : 0;
  ECContext.Cpsr |= (EFlags & (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC)) ? (1U << 30) : 0;
  ECContext.Cpsr |= (EFlags & (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC)) ? (1U << 31) : 0;

  // Clear FEX's internal AFP bits (NEP/AH) so native ARM64EC handlers and exception
  // dispatchers never observe FEX's modified scalar/NaN semantics.
  ECContext.Fpcr = FEX::Windows::ARM64EC::ClearAFPBits(FPCR);
  ECContext.Fpsr = FPSR;
  Thread->CurrentFrame->AFPActive = 0;

  memset(&ECContext.Bcr, 0, sizeof(ECContext) - offsetof(ARM64_NT_CONTEXT, Bcr));

  // TODO: These are super incorrect for debug registers.
  if constexpr (false) {
    // Debug registers
    ECContext.Bvr[0] = State.Dr[0];
    ECContext.Bvr[1] = State.Dr[1];
    ECContext.Bvr[2] = State.Dr[2];
    ECContext.Bvr[3] = State.Dr[3];
    ECContext.Bcr[0] = State.Dr6;
    ECContext.Bcr[1] = State.Dr7;
  }
}

static void RaiseExceptionFromState(FEXCore::Core::InternalThreadState* Thread, const EXCEPTION_RECORD& Rec, uint32_t FPCR, uint32_t FPSR) {
  auto& State = Thread->CurrentFrame->State;
  auto& Fault = Thread->CurrentFrame->SynchronousFaultData;

  const uint64_t GuestSp = State.gregs[FEXCore::X86State::REG_RSP];
  uint64_t GuestPc = State.rip;
  uint64_t GuestRax = State.gregs[FEXCore::X86State::REG_RAX];
  uint64_t GuestRcx = State.gregs[FEXCore::X86State::REG_RCX];

  BOOL FirstChance = TRUE;
  EXCEPTION_RECORD GuestRec = FEX::Windows::HandleGuestException(Fault, Rec, GuestPc, GuestRax, GuestRcx, FirstChance);
  if (GuestRec.ExceptionCode == EXCEPTION_BREAKPOINT) {
    // INT3 will set RIP to the instruction following it, undo this (any edge cases with multibyte instructions that trigger breakpoints are bugs present in Windows also)
    GuestPc -= 1;
  }

  const auto CPUArea = GetCPUArea();
  const auto* Teb = reinterpret_cast<__TEB*>(NtCurrentTeb());
  const uint32_t Doorbell = CPUArea.Area && CPUArea.Area->SuspendDoorbell ? *CPUArea.Area->SuspendDoorbell : 1U;
  const auto DirectCheck = FEX::Windows::ARM64EC::CheckDirectDispatchGuestException(
    FirstChance != FALSE, WineSyscallDispatcher != nullptr, KiUserExceptionDispatcher != 0,
    Teb && Teb->Peb ? Teb->Peb->BeingDebugged != FALSE : true, Doorbell, GuestSp, Teb ? reinterpret_cast<uint64_t>(Teb->Tib.StackLimit) : 0,
    Teb ? reinterpret_cast<uint64_t>(Teb->Tib.StackBase) : 0);

  auto PopulateGuestContext = [&](ARM64_NT_CONTEXT& GuestContext) {
    // StoreStateToPackedECContext must run before clearing RFLAG_TF_RAW_LOC below so GuestContext.Cpsr
    // reflects the pre-exception TF state, matching RaiseException's prior ordering.
    StoreStateToPackedECContext(Thread, FPCR, FPSR, GuestContext);
    GuestContext.Pc = GuestPc;
    GuestContext.X8 = GuestRax;
    GuestContext.X0 = GuestRcx;
    if (GuestRec.ExceptionCode == EXCEPTION_SINGLE_STEP) {
      GuestContext.Cpsr &= ~(1U << 21); // PSTATE.SS
    }

    // X64 Windows always clears TF, DF and AF when handling an exception, restoring after.
    // Current ARM64EC windows can only restore NZCV+SS when returning from an exception and other flags are left untouched from the handler context.
    // TODO: Can extend wine to support this by mapping the remaining EFlags into reserved cpsr members.
    if (State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC]) {
      uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
      EFlags &= ~(1U << FEXCore::X86State::RFLAG_TF_RAW_LOC);
      CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);
    }
  };

  if (DirectCheck.Allowed) {
    // Write the packed ARM64EC context directly into the disjoint guest-stack exception frame,
    // avoiding a 912-byte emulator-stack temporary and memcpy on every direct VEH dispatch.
    auto* Layout = reinterpret_cast<WineExcStackLayout*>(DirectCheck.TargetSp);
    PopulateGuestContext(Layout->Context);
    FEX::Windows::ARM64EC::InitWineEmptyXState(
      Layout->ContextEx, static_cast<uint32_t>(sizeof(Layout->Context)),
      static_cast<int32_t>(offsetof(WineExcStackLayout, Redzone) - offsetof(WineExcStackLayout, ContextEx)));
    Layout->Rec = GuestRec;
    Layout->Align = 0;
    Layout->Sp = GuestSp;
    Layout->Pc = GuestPc;
    Layout->Redzone[0] = 0;
    Layout->Redzone[1] = 0;

    // Sync hardware FPCR/FPSR to the sanitized guest context (in particular clearing FEX's
    // internal FEAT_AFP NEP/AH bits) because jumping directly to KiUserExceptionDispatcher
    // bypasses Wine's syscall-return FPCR/FPSR reload.
    uint64_t CurFPCR, CurFPSR;
    __asm volatile("mrs %[fpcr], fpcr; mrs %[fpsr], fpsr" : [fpcr] "=r"(CurFPCR), [fpsr] "=r"(CurFPSR));
    if (CurFPCR != Layout->Context.Fpcr) {
      const uint64_t TargetFPCR = Layout->Context.Fpcr;
      __asm volatile("msr fpcr, %[fpcr]" ::[fpcr] "r"(TargetFPCR));
    }
    if (CurFPSR != Layout->Context.Fpsr) {
      const uint64_t TargetFPSR = Layout->Context.Fpsr;
      __asm volatile("msr fpsr, %[fpsr]" ::[fpsr] "r"(TargetFPSR));
    }

    if (auto* FrontendData = GetFrontendThreadData(Thread)) {
      FrontendData->PendingConsistentException.Arm(GuestPc, GuestSp, GuestRec.ExceptionCode);
    }
    JumpSetStack(KiUserExceptionDispatcher, DirectCheck.TargetSp);
  }

  ARM64_NT_CONTEXT GuestContext;
  PopulateGuestContext(GuestContext);
  NtRaiseExceptionNative(&GuestRec, &GuestContext, FirstChance);
}

static void RethrowGuestException(FEXCore::Core::InternalThreadState* Thread, const EXCEPTION_RECORD& Rec, ARM64_NT_CONTEXT& HostContext,
                                  std::optional<uint64_t> CachedRestoredRIP = std::nullopt) {
  LogMan::Msg::DFmt("Reconstructing context");
  if (!IsDispatcherAddress(HostContext.Pc)) {
    ReconstructThreadState(Thread, HostContext, CachedRestoredRIP);
  }
  LogMan::Msg::DFmt("pc: {:X} rip: {:X}", HostContext.Pc, Thread->CurrentFrame->State.rip);

  RaiseExceptionFromState(Thread, Rec, HostContext.Fpcr, HostContext.Fpsr);
}

static bool DropStaleNoExecBlock(FEXCore::Core::CpuStateFrame* Frame);

[[noreturn]]
static void SynchronousExceptionHandler(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame) {
  // Coming in to this function, the guest state is synchronized and the host thread is in a safe location.
  if (DropStaleNoExecBlock(Frame)) {
    LogMan::Msg::DFmt("Dropped an outdated NoExec block: rip: {:X}", Frame->State.rip);
    ResumeSimulation();
  }

  auto Thread = Frame->Thread;
  auto& Fault = Thread->CurrentFrame->SynchronousFaultData;

  uint64_t FPCR, FPSR;
  __asm volatile("mrs %[fpcr], fpcr" : [fpcr] "=r"(FPCR));
  __asm volatile("mrs %[fpsr], fpsr" : [fpsr] "=r"(FPSR));

  EXCEPTION_RECORD Record = {};

  switch (Fault.Signal) {
  case FEXCore::Core::FAULT_SIGILL: Record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION; break;
  case FEXCore::Core::FAULT_SIGTRAP:
    switch (Fault.TrapNo) {
    case FEXCore::X86State::X86_TRAPNO_DB: Record.ExceptionCode = EXCEPTION_SINGLE_STEP; break;
    case FEXCore::X86State::X86_TRAPNO_BP: Record.ExceptionCode = EXCEPTION_BREAKPOINT; break;
    default: LogMan::Msg::EFmt("Unknown SIGTRAP trap: {}", Fault.TrapNo); break;
    }
    break;
  case FEXCore::Core::FAULT_SIGSEGV: Record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION; break;
  default: ERROR_AND_DIE_FMT("Unknown fault signal"); break;
  }

  RaiseExceptionFromState(Thread, Record, static_cast<uint32_t>(FPCR), static_cast<uint32_t>(FPSR));
  ERROR_AND_DIE_FMT("This should always noreturn");
}

class ECSyscallHandler : public FEXCore::HLE::SyscallHandler, public FEXCore::Allocator::FEXAllocOperators {
public:
  ECSyscallHandler() = default;

  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    ProcessPendingCrossProcessEmulatorWork();

    // Manually raise an exeption with the current JIT state packed into a native context, ntdll handles this and
    // reenters the JIT (see dlls/ntdll/signal_arm64ec.c in wine).
    uint64_t FPCR, FPSR;
    __asm volatile("mrs %[fpcr], fpcr" : [fpcr] "=r"(FPCR));
    __asm volatile("mrs %[fpsr], fpsr" : [fpsr] "=r"(FPSR));

    auto* Thread = GetCPUArea().ThreadState();
    KiUserExceptionDispatcherStackLayout DispatchArgs;
    StoreStateToPackedECContext(Thread, static_cast<uint32_t>(FPCR), static_cast<uint32_t>(FPSR), DispatchArgs.Context);
    memset(DispatchArgs.Pad, 0, sizeof(DispatchArgs) - offsetof(KiUserExceptionDispatcherStackLayout, Pad));
    DispatchArgs.Rec.ExceptionCode = STATUS_EMULATION_SYSCALL;
    // PC is expected to hold the return address after the thunk, so skip over the INT 2E/SYSCALL instruction.
    DispatchArgs.Context.Pc += 2;
    JumpSetStack(KiUserExceptionDispatcher, reinterpret_cast<uintptr_t>(&DispatchArgs));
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
    ProcessPendingCrossProcessEmulatorWork();
  }

  FEXCore::HLE::Arm64ECFastLeafKind ClassifyArm64ECFastLeaf(uint64_t NativeECAddress) const override {
    return ::ClassifyArm64ECFastLeaf(NativeECAddress);
  }

  size_t CollectArm64ECFastLeafPages(uint64_t NativeECAddress, std::span<uint64_t> OutPages) const override {
    for (uint16_t Cur = FastLeafBucketHead[FastLeafBucketIndex(NativeECAddress)].load(std::memory_order_acquire); Cur != 0;
         Cur = FastLeafEntries[Cur - 1].NextInBucket) {
      const auto& Entry = FastLeafEntries[Cur - 1];
      if (!Entry.Unmapped.load(std::memory_order_acquire) && Entry.NativeECAddr == NativeECAddress && Entry.Active.load(std::memory_order_acquire)) {
        const uint64_t ResolvedAddr = Entry.ResolvedNativeECAddr ? Entry.ResolvedNativeECAddr : Entry.NativeECAddr;
        size_t PageCount = 0;
        if (!FEXCore::CollectArm64ECFastLeafChainPages(
              Entry.FFSAddr, Entry.NativeECAddr, ResolvedAddr, Entry.CodeHashLen ? Entry.CodeHashLen : 4U, Entry.HopCount,
              Entry.HopTargetAddr, Entry.IatSlotAddr, Entry.HopSiteBytes, OutPages, PageCount, FEXCore::Utils::FEX_PAGE_SIZE,
              Entry.TargetFfsAddr, Entry.IcallHelperAddr, Entry.IcallCheckSlotAddr)) {
          return 0;
        }
        return PageCount;
      }
    }
    return 0;
  }

  uint64_t ResolveArm64ECEntryThunk(uint64_t BlockEntry, uint64_t NativeECAddress) const override {
    MEMORY_BASIC_INFORMATION TargetInfo {};
    MEMORY_BASIC_INFORMATION ThunkInfo {};
    bool CrossImage = false;
    return ResolveValidatedEntryThunk(BlockEntry, NativeECAddress, TargetInfo, ThunkInfo, /*AllowCrossImage=*/false, CrossImage);
  }

  Arm64ECEntryThunkInfo ResolveArm64ECEntryThunkInfo(uint64_t BlockEntry, uint64_t NativeECAddress) const override {
    Arm64ECEntryThunkInfo Result {};
    const uint64_t CapturedNoFPEpoch = NoFPMemoryMutationEpoch.load(std::memory_order_acquire);
    MEMORY_BASIC_INFORMATION TargetInfo {};
    MEMORY_BASIC_INFORMATION ThunkInfo {};
    bool CrossImage = false;
    const uint64_t EntryThunk = ResolveValidatedEntryThunk(BlockEntry, NativeECAddress, TargetInfo, ThunkInfo,
                                                           /*AllowCrossImage=*/true, CrossImage);
    if (EntryThunk == 0) {
      return Result;
    }
    if (CrossImage) {
      Result.CrossDllResolved = true;
      size_t TrackedCount = Result.TrackedPageCount;
      if (!FEXCore::CollectArm64ECEntryThunkPages(NativeECAddress, EntryThunk, 4U, 0, Result.TrackedPages, TrackedCount,
                                                  FEXCore::Utils::FEX_PAGE_SIZE)) {
        return {};
      }
      Result.TrackedPageCount = static_cast<uint8_t>(TrackedCount);
    }
    Result.EntryThunk = EntryThunk;

    const auto Analysis = AnalyzeEntryThunkTarget(BlockEntry, NativeECAddress, EntryThunk, TargetInfo, ThunkInfo, CrossImage,
                                                  /*TrackIndirectExecPages=*/false, CapturedNoFPEpoch, Result.TrackedPages,
                                                  Result.TrackedPageCount);
    Result.AutoLeafKind = Analysis.AutoLeafKind;
    Result.FusedKind = Analysis.FusedKind;
    Result.CrossDllResolved = CrossImage || Analysis.CrossDllResolved;
    if (Analysis.TrackedPageCount != 0) {
      Result.TrackedPages = Analysis.TrackedPages;
      Result.TrackedPageCount = Analysis.TrackedPageCount;
    }
    return Result;
  }

private:
  struct EntryThunkAnalysis {
    FEXCore::Arm64ECStandardEntryThunkKind FusedKind {FEXCore::Arm64ECStandardEntryThunkKind::None};
    FEXCore::HLE::Arm64ECFastLeafKind AutoLeafKind {FEXCore::HLE::Arm64ECFastLeafKind::None};
    uint32_t AutoLeafBodySize {};
    uint32_t EntryThunkVerifiedBytes {};
    uint64_t GotSlotAddress {};
    bool CrossDllResolved {false};
    bool LockContended {false};
    uint8_t TrackedPageCount {};
    std::array<uint64_t, Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> TrackedPages {};
    uint8_t ExtraTrackedPageCount {};
    std::array<uint64_t, FEXCore::HLE::Arm64ECIndirectTarget::MAX_EXTRA_TRACKED_PAGES> ExtraTrackedPages {};
  };

  EntryThunkAnalysis AnalyzeEntryThunkTarget(
    uint64_t BlockEntry, uint64_t NativeECAddress, uint64_t EntryThunk, const MEMORY_BASIC_INFORMATION& TargetInfo,
    const MEMORY_BASIC_INFORMATION& ThunkInfo, bool CrossImage, bool TrackIndirectExecPages, uint64_t CapturedNoFPEpoch,
    const std::array<uint64_t, Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES>& BaseTrackedPages = {}, uint8_t BaseTrackedCount = 0) const {
    EntryThunkAnalysis Result {};

    const uintptr_t ThunkRegionEnd = reinterpret_cast<uintptr_t>(ThunkInfo.BaseAddress) + ThunkInfo.RegionSize;
    const size_t ThunkAvailBytes = ThunkRegionEnd > EntryThunk ? (ThunkRegionEnd - EntryThunk) : 0;
    constexpr size_t MaxThunkWords = 32;
    const size_t ReadBytes = std::min<size_t>(MaxThunkWords * sizeof(uint32_t), ThunkAvailBytes);
    if (ReadBytes < 17 * sizeof(uint32_t)) {
      return Result;
    }

    uint32_t ThunkWords[MaxThunkWords];
    const size_t CopiedThunk = FEXCore::FaultSafeGuestRead::CopyGuestBytes(ThunkWords, reinterpret_cast<const void*>(EntryThunk), ReadBytes);
    const auto Ver = FEXCore::VerifyArm64ECEntryThunk(ThunkWords, CopiedThunk / sizeof(uint32_t), EntryThunk);
    if (Ver.Kind == FEXCore::Arm64ECStandardEntryThunkKind::None) {
      return Result;
    }

    // Verify that the `$ientry_thunk`'s GOT/IAT slot points to FEX's RetToEntryThunk and resides
    // in a committed, non-guard page of the same MEM_IMAGE:
    //  a) Read-only (`PAGE_READONLY` / `PAGE_EXECUTE_READ`, e.g. MSVC `.rdata`/`.mrdata`), or
    //  b) Writable (`PAGE_READWRITE` / `PAGE_WRITECOPY`, e.g. Wine/llvm-mingw `.data`) when the
    //     slot is the image's PE CHPE `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_ret`.
    if ((Ver.GotSlotAddress & 7ULL) != 0 || Ver.GotSlotAddress >= (1ULL << 47)) {
      return Result;
    }
    MEMORY_BASIC_INFORMATION GotInfo {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(Ver.GotSlotAddress), &GotInfo, sizeof(GotInfo)) || GotInfo.State != MEM_COMMIT ||
        GotInfo.Type != MEM_IMAGE || GotInfo.AllocationBase != TargetInfo.AllocationBase) {
      return Result;
    }
    const bool GotProtReadOnly = (GotInfo.Protect == PAGE_READONLY || GotInfo.Protect == PAGE_EXECUTE_READ);
    const bool GotProtWritable = (GotInfo.Protect == PAGE_READWRITE || GotInfo.Protect == PAGE_WRITECOPY);
    if (!GotProtReadOnly && !GotProtWritable) {
      return Result;
    }
    const uintptr_t GotEnd = reinterpret_cast<uintptr_t>(GotInfo.BaseAddress) + GotInfo.RegionSize;
    if (GotEnd <= Ver.GotSlotAddress || (GotEnd - Ver.GotSlotAddress) < sizeof(uint64_t)) {
      return Result;
    }
    uint64_t GotTarget {};
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&GotTarget, reinterpret_cast<const void*>(Ver.GotSlotAddress), sizeof(GotTarget)) !=
          sizeof(GotTarget) ||
        GotTarget != reinterpret_cast<uint64_t>(&RetToEntryThunk)) {
      return Result;
    }
    if (!GotProtReadOnly && !IsImageChpeDispatchRetSlot(reinterpret_cast<uint64_t>(TargetInfo.AllocationBase), Ver.GotSlotAddress)) {
      return Result;
    }

    ImageRegionQueryCache RegionCache {};
    RegionCache.Seed(TargetInfo);
    RegionCache.Seed(ThunkInfo);
    RegionCache.Seed(GotInfo);

    const auto EnsureTrackedReadOnlyExec = [](uint64_t Addr) -> bool {
      if (!InvalidationTracker) {
        return false;
      }
      const auto Range = InvalidationTracker->QueryExecutableRange(Addr);
      return Range.Size != 0 && !Range.Writable;
    };

    // Step 1: Check lock-free if a 0..4 arg standard integer/void target (directly or through up to
    // 2 bounded `b` / `PAGE_READONLY` IAT tail-jump hops) is a verified pure DAG leaf (zero
    // FP/SP/calls/loops, memory strictly TEB/PC-rel or single-page x0 + [0, 32) with <= 1 write).
    FEXCore::Arm64ECPureLeafSafetyResult LeafSafety {};
    FEXCore::Arm64ECFastLeafHopChain LeafHopChain {};
    size_t LeafResolvedAvailBytes = 0;
    bool LeafCrossDll = false;
    bool LeafHopsResolved = false;
    const bool EligibleForAutoLeaf =
      (Ver.Kind == FEXCore::Arm64ECStandardEntryThunkKind::Void4 || Ver.Kind == FEXCore::Arm64ECStandardEntryThunkKind::Int4);
    if (EligibleForAutoLeaf) {
      if (ResolveFastLeafHopsInProcess(static_cast<uintptr_t>(NativeECAddress), LeafHopChain, LeafResolvedAvailBytes, LeafCrossDll,
                                       /*AllowIcallHelper=*/false, &RegionCache)) {
        LeafHopsResolved = true;
        constexpr size_t MaxLeafWords = 128;
        const size_t LeafReadBytes = std::min<size_t>(MaxLeafWords * sizeof(uint32_t), LeafResolvedAvailBytes);
        if (LeafReadBytes >= sizeof(uint32_t)) {
          uint32_t LeafWords[MaxLeafWords];
          const size_t CopiedLeaf =
            FEXCore::FaultSafeGuestRead::CopyGuestBytes(LeafWords, reinterpret_cast<const void*>(LeafHopChain.ResolvedAddr), LeafReadBytes);
          LeafSafety = FEXCore::VerifyArm64ECPureLeafSafety(LeafWords, CopiedLeaf / sizeof(uint32_t));
          if (((LeafSafety.Safety == FEXCore::Arm64ECPureLeafSafety::PureSinglePtrX0 ||
                LeafSafety.Safety == FEXCore::Arm64ECPureLeafSafety::PureAlignedWriteX0) &&
               LeafHopChain.ClobbersX0) ||
              (LeafSafety.Safety == FEXCore::Arm64ECPureLeafSafety::PureAlignedWriteX1 && (LeafHopChain.ClobberedRegMask & (1U << 1)) != 0)) {
            LeafSafety = {};
          }
        }
      }
    }

    bool WantAutoLeaf = LeafSafety.Safety != FEXCore::Arm64ECPureLeafSafety::Unsafe;
    if (WantAutoLeaf && TrackIndirectExecPages) {
      // Caller already ensured NativeECAddress's start page is tracked RX; verify end page if straddling.
      const uint32_t WrapperBytes =
        LeafHopChain.HopCount > 0 ? (LeafHopChain.HopSiteBytes[0] ? LeafHopChain.HopSiteBytes[0] : 4U) : LeafSafety.VerifiedBytes;
      if (WrapperBytes > 1 && (((NativeECAddress + (WrapperBytes - 1)) >> 12) != (NativeECAddress >> 12)) &&
          !EnsureTrackedReadOnlyExec(NativeECAddress + (WrapperBytes - 1))) {
        WantAutoLeaf = false;
      }
    }

    bool WantFused = RetToEntryFastReturnEnabled != 0 && !FusedEntryGloballyRevoked.load(std::memory_order_acquire);
    if (WantFused && TrackIndirectExecPages) {
      // Caller already ensured EntryThunk's start page is tracked RX; verify end page if straddling.
      if (Ver.VerifiedBytes > 1 && (((EntryThunk + (Ver.VerifiedBytes - 1)) >> 12) != (EntryThunk >> 12)) &&
          !EnsureTrackedReadOnlyExec(EntryThunk + (Ver.VerifiedBytes - 1))) {
        WantFused = false;
      }
    }

    // Step 2: When not promoted to DirectCallECLeaf*, check if the target is a verified
    // zero-FPCR native call graph (bounded same-image BFS):
    //  - `!NeedsQSave` (zero FP insns, zero v6..v31 accesses) -> `ExitFunctionECFusedNoFP_*`
    //  - `NeedsQSave`  (zero FP insns, may use v6..v31 integer/mem SIMD) -> `ExitFunctionECFusedNoFPCR_*`
    const auto NoFPKind = FEXCore::ToNoFPFusedEntryKind(Ver.Kind);
    const auto NoFPCRKind = FEXCore::ToNoFPCRFusedEntryKind(Ver.Kind);
    NoFPLeafVerification NoFPInfo {};
    uint64_t NoFPVerifiedEpoch = CapturedNoFPEpoch;
    bool WantNoFP = WantFused && !WantAutoLeaf && NoFPKind != FEXCore::Arm64ECStandardEntryThunkKind::None &&
                    !FusedNoFPEntryGloballyRevoked.load(std::memory_order_acquire);
    if (WantNoFP && !VerifyNoFPLeafChainInProcess(static_cast<uintptr_t>(NativeECAddress), NoFPInfo, NoFPVerifiedEpoch, &RegionCache,
                                                  LeafHopsResolved ? &LeafHopChain : nullptr, LeafResolvedAvailBytes, LeafCrossDll,
                                                  CapturedNoFPEpoch)) {
      WantNoFP = false;
    }

    // Ensure every NoFP body/hop/IAT/sub-target page is tracked in InvalidationTracker BEFORE
    // taking ThreadCreationMutex (avoiding lock nesting).
    if (WantNoFP && TrackIndirectExecPages) {
      if (!InvalidationTracker) {
        WantNoFP = false;
      } else {
        for (uint8_t i = 0; WantNoFP && i < NoFPInfo.PageCount; ++i) {
          const auto& Entry = NoFPInfo.TrackedPageEntries[i];
          if (Entry.ExpectedProt == PAGE_EXECUTE_READ) {
            if (!EnsureTrackedReadOnlyExec(Entry.Page)) {
              WantNoFP = false;
            }
          }
        }
        for (uint8_t h = 0; WantNoFP && h < NoFPInfo.HopChain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
          if (NoFPInfo.HopChain.IatSlotAddr[h] != 0 &&
              !InvalidationTracker->IsRangeReadOnly(NoFPInfo.HopChain.IatSlotAddr[h], sizeof(uint64_t))) {
            WantNoFP = false;
          }
        }
      }
    } else if (WantNoFP && (CrossImage || NoFPInfo.CrossDll)) {
      if (!InvalidationTracker) {
        WantNoFP = false;
      } else {
        bool ChainTracked = true;
        for (uint8_t i = 0; ChainTracked && i < NoFPInfo.PageCount; ++i) {
          ChainTracked = InvalidationTracker->IsRangeReadOnly(NoFPInfo.TrackedPageEntries[i].Page, FEXCore::Utils::FEX_PAGE_SIZE);
        }
        if (!ChainTracked) {
          WantNoFP = false;
        }
      }
    }

    // For cross-image targets, ensure every target/hop/IAT/thunk/RO-GOT page is tracked as
    // read-only in InvalidationTracker BEFORE taking ThreadCreationMutex (avoiding lock nesting).
    if (WantAutoLeaf && (CrossImage || LeafCrossDll)) {
      if (!InvalidationTracker) {
        WantAutoLeaf = false;
      } else {
        const uint32_t BodyLen = LeafSafety.VerifiedBytes ? LeafSafety.VerifiedBytes : 4U;
        bool ChainTracked = true;
        if (LeafHopChain.HopCount == 0) {
          ChainTracked = InvalidationTracker->IsRangeReadOnly(NativeECAddress, BodyLen);
        } else {
          ChainTracked = InvalidationTracker->IsRangeReadOnly(NativeECAddress, LeafHopChain.HopSiteBytes[0] ? LeafHopChain.HopSiteBytes[0] : 4U);
          for (uint8_t h = 0; ChainTracked && h < LeafHopChain.HopCount && h < FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS; ++h) {
            if (LeafHopChain.IatSlotAddr[h] != 0) {
              ChainTracked = InvalidationTracker->IsRangeReadOnly(LeafHopChain.IatSlotAddr[h], sizeof(uint64_t));
            }
            if (ChainTracked && h + 1 < LeafHopChain.HopCount && LeafHopChain.HopTargetAddr[h] != 0) {
              ChainTracked = InvalidationTracker->IsRangeReadOnly(LeafHopChain.HopTargetAddr[h],
                                                                  LeafHopChain.HopSiteBytes[h + 1] ? LeafHopChain.HopSiteBytes[h + 1] : 4U);
            }
          }
          if (ChainTracked) {
            ChainTracked = InvalidationTracker->IsRangeReadOnly(LeafHopChain.ResolvedAddr, BodyLen);
          }
        }
        if (!ChainTracked) {
          WantAutoLeaf = false;
        }
      }
    }

    if (WantFused && CrossImage) {
      if (!InvalidationTracker || !InvalidationTracker->IsRangeReadOnly(EntryThunk, Ver.VerifiedBytes) ||
          (GotProtReadOnly && !InvalidationTracker->IsRangeReadOnly(Ver.GotSlotAddress, sizeof(uint64_t)))) {
        WantFused = false;
      }
    }

    if (!WantAutoLeaf && !WantFused) {
      return Result;
    }

    bool InvalidateNoFPCache = false;
    {
      std::unique_lock Lock(ThreadCreationMutex, std::defer_lock);
      if (!TryLockThreadCreationMutexFromJIT(Lock)) {
        Result.LockContended = true;
        if (WantAutoLeaf) {
          Result.AutoLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable;
        }
        return Result;
      }

      if (WantAutoLeaf) {
        bool RegisteredCrossDll = LeafCrossDll;
        const auto AutoKind = TryRegisterAutoDirectLeafLocked(BlockEntry, NativeECAddress, LeafSafety, LeafHopChain, RegisteredCrossDll);
        if (IsDirectLeafKind(AutoKind)) {
          if (!TrackIndirectExecPages && (CrossImage || RegisteredCrossDll)) {
            std::array<uint64_t, Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> LeafPages {};
            const size_t LeafPageCount = CollectArm64ECFastLeafPages(NativeECAddress, LeafPages);
            auto CandidatePages = BaseTrackedPages;
            size_t CandidateCount = BaseTrackedCount;
            bool TrackedOk = LeafPageCount != 0;
            for (size_t i = 0; TrackedOk && i < LeafPageCount; ++i) {
              TrackedOk = FEXCore::AddArm64ECTrackedPageRange(LeafPages[i], FEXCore::Utils::FEX_PAGE_SIZE, CandidatePages, CandidateCount,
                                                              FEXCore::Utils::FEX_PAGE_SIZE);
            }
            if (TrackedOk) {
              Result.TrackedPages = CandidatePages;
              Result.TrackedPageCount = static_cast<uint8_t>(CandidateCount);
              Result.AutoLeafKind = AutoKind;
              Result.CrossDllResolved = true;
              Result.AutoLeafBodySize = ::LookupArm64ECFastLeafBodySize(NativeECAddress);
              return Result;
            }
          } else {
            Result.AutoLeafKind = AutoKind;
            Result.CrossDllResolved = RegisteredCrossDll;
            Result.AutoLeafBodySize = ::LookupArm64ECFastLeafBodySize(NativeECAddress);
            return Result;
          }
        } else if (AutoKind == FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) {
          Result.AutoLeafKind = AutoKind;
        }
      }

      if (WantFused) {
        auto CandidatePages = BaseTrackedPages;
        size_t CandidateCount = BaseTrackedCount;
        const bool PagesOk =
          !CrossImage || FEXCore::CollectArm64ECEntryThunkPages(NativeECAddress, EntryThunk, Ver.VerifiedBytes, Ver.GotSlotAddress,
                                                                CandidatePages, CandidateCount, FEXCore::Utils::FEX_PAGE_SIZE);
        if (PagesOk && TryTrackFusedEntryPagesLocked(reinterpret_cast<uint64_t>(TargetInfo.AllocationBase), NativeECAddress, EntryThunk,
                                                     Ver.VerifiedBytes, Ver.GotSlotAddress, GotInfo.Protect)) {
          if (CrossImage) {
            Result.TrackedPages = CandidatePages;
            Result.TrackedPageCount = static_cast<uint8_t>(CandidateCount);
          }
          Result.FusedKind = Ver.Kind;
          Result.EntryThunkVerifiedBytes = Ver.VerifiedBytes;
          Result.GotSlotAddress = Ver.GotSlotAddress;

          if (WantNoFP) {
            auto NoFPCandidatePages = CandidatePages;
            size_t NoFPCandidateCount = CandidateCount;
            bool NoFPPagesOk = true;
            if (!TrackIndirectExecPages && (CrossImage || NoFPInfo.CrossDll)) {
              if (!CrossImage) {
                NoFPPagesOk = FEXCore::CollectArm64ECEntryThunkPages(NativeECAddress, EntryThunk, Ver.VerifiedBytes, Ver.GotSlotAddress,
                                                                     NoFPCandidatePages, NoFPCandidateCount, FEXCore::Utils::FEX_PAGE_SIZE);
              }
              for (uint8_t i = 0; NoFPPagesOk && i < NoFPInfo.PageCount; ++i) {
                NoFPPagesOk = FEXCore::AddArm64ECTrackedPageRange(NoFPInfo.Pages[i], FEXCore::Utils::FEX_PAGE_SIZE, NoFPCandidatePages,
                                                                  NoFPCandidateCount, FEXCore::Utils::FEX_PAGE_SIZE);
              }
            }
            if (NoFPPagesOk && TryTrackFusedNoFPEntryPagesLocked(NoFPInfo, NoFPVerifiedEpoch)) {
              Result.FusedKind = NoFPInfo.NeedsQSave ? NoFPCRKind : NoFPKind;
              if (!TrackIndirectExecPages && (CrossImage || NoFPInfo.CrossDll)) {
                Result.TrackedPages = NoFPCandidatePages;
                Result.TrackedPageCount = static_cast<uint8_t>(NoFPCandidateCount);
                Result.CrossDllResolved = true;
              }
              if (TrackIndirectExecPages) {
                Result.ExtraTrackedPageCount = NoFPInfo.PageCount;
                Result.ExtraTrackedPages = NoFPInfo.Pages;
              }
            } else if (NoFPPagesOk) {
              InvalidateNoFPCache = true;
            }
          }
        } else if (WantNoFP) {
          InvalidateNoFPCache = true;
        }
      }
    }

    if (InvalidateNoFPCache) {
      // Acquire NoFPVerifyCacheMutex strictly outside ThreadCreationMutex.
      InvalidateNoFPVerifyCacheSlot(NativeECAddress, NoFPVerifiedEpoch);
    }

    return Result;
  }
  static uint64_t ResolveValidatedEntryThunk(uint64_t BlockEntry, uint64_t NativeECAddress, MEMORY_BASIC_INFORMATION& TargetInfo,
                                             MEMORY_BASIC_INFORMATION& ThunkInfo, bool AllowCrossImage, bool& OutCrossImage) {
    OutCrossImage = false;
    if ((NativeECAddress & 3ULL) != 0 || NativeECAddress < 4 || NativeECAddress >= (1ULL << 47) || !RtlIsEcCode(NativeECAddress)) {
      return 0;
    }

    // Require NativeECAddress - 4 and NativeECAddress to lie in committed PAGE_EXECUTE_READ
    // MEM_IMAGE regions of the same image (exact equality rejects PAGE_GUARD and writable/JIT pages).
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress - 4), &TargetInfo, sizeof(TargetInfo)) ||
        TargetInfo.State != MEM_COMMIT || TargetInfo.Type != MEM_IMAGE || TargetInfo.Protect != PAGE_EXECUTE_READ ||
        !TargetInfo.AllocationBase) {
      return 0;
    }
    const uintptr_t TargetRegionEnd = reinterpret_cast<uintptr_t>(TargetInfo.BaseAddress) + TargetInfo.RegionSize;
    if (NativeECAddress + 4 > TargetRegionEnd) {
      if (NativeECAddress > TargetRegionEnd) {
        return 0;
      }
      MEMORY_BASIC_INFORMATION EntryInfo {};
      if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress), &EntryInfo, sizeof(EntryInfo)) || EntryInfo.State != MEM_COMMIT ||
          EntryInfo.Type != MEM_IMAGE || EntryInfo.Protect != PAGE_EXECUTE_READ || EntryInfo.AllocationBase != TargetInfo.AllocationBase) {
        return 0;
      }
      const uintptr_t EntryRegionEnd = reinterpret_cast<uintptr_t>(EntryInfo.BaseAddress) + EntryInfo.RegionSize;
      if (NativeECAddress + 4 > EntryRegionEnd) {
        return 0;
      }
    }

    // Same-image callers invalidate simultaneously with the target image on unload. Cross-image
    // callers are permitted only when AllowCrossImage is true AND every dependent target page
    // (`NativeEC - 4`, `NativeEC`, `EntryThunk`, and any fused/hop pages) is tracked via
    // InvalidationTracker and returned in TrackedPages with DiskCache disabled.
    const uintptr_t TargetRegionBase = reinterpret_cast<uintptr_t>(TargetInfo.BaseAddress);
    bool SameImage = (BlockEntry >= TargetRegionBase && BlockEntry < TargetRegionEnd);
    if (!SameImage) {
      MEMORY_BASIC_INFORMATION BlockInfo {};
      SameImage = ::VirtualQuery(reinterpret_cast<LPCVOID>(BlockEntry), &BlockInfo, sizeof(BlockInfo)) && BlockInfo.State == MEM_COMMIT &&
                  BlockInfo.Type == MEM_IMAGE && BlockInfo.AllocationBase == TargetInfo.AllocationBase;
    }
    if (!SameImage) {
      if (!AllowCrossImage || !InvalidationTracker) {
        return 0;
      }
      OutCrossImage = true;
    }

    int32_t RawWord {};
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&RawWord, reinterpret_cast<const void*>(NativeECAddress - 4), sizeof(RawWord)) !=
        sizeof(RawWord)) {
      return 0;
    }

    // Reject zero and `blr x16` (0xd63f0200, exit-thunk return marker).
    if (RawWord == 0 || static_cast<uint32_t>(RawWord) == 0xd63f0200U) {
      return 0;
    }

    // Match ExitFunctionSuspendResumePoint: sign-extend 32-bit word, clear bits [1:0], add to NativeECAddress.
    const int64_t Offset = static_cast<int64_t>(RawWord) & ~int64_t {3};
    const uint64_t EntryThunk = NativeECAddress + static_cast<uint64_t>(Offset);
    if (EntryThunk == NativeECAddress || (EntryThunk & 3ULL) != 0 || EntryThunk >= (1ULL << 47) || !RtlIsEcCode(EntryThunk)) {
      return 0;
    }

    if (EntryThunk >= TargetRegionBase && EntryThunk + 4 <= TargetRegionEnd) {
      ThunkInfo = TargetInfo;
    } else {
      if (!::VirtualQuery(reinterpret_cast<LPCVOID>(EntryThunk), &ThunkInfo, sizeof(ThunkInfo)) || ThunkInfo.State != MEM_COMMIT ||
          ThunkInfo.Type != MEM_IMAGE || ThunkInfo.Protect != PAGE_EXECUTE_READ || ThunkInfo.AllocationBase != TargetInfo.AllocationBase) {
        return 0;
      }
      const uintptr_t ThunkRegionEnd = reinterpret_cast<uintptr_t>(ThunkInfo.BaseAddress) + ThunkInfo.RegionSize;
      if (EntryThunk + 4 > ThunkRegionEnd) {
        return 0;
      }
    }

    if (OutCrossImage) {
      if (!InvalidationTracker->IsRangeReadOnly(NativeECAddress - 4, 8) || !InvalidationTracker->IsRangeReadOnly(EntryThunk, 4)) {
        return 0;
      }
    }

    return EntryThunk;
  }

  FEXCore::HLE::Arm64ECIndirectTarget ResolveArm64ECIndirectTarget(FEXCore::Core::InternalThreadState*,
                                                                   uint64_t NativeECAddress) const override {
    using Kind = FEXCore::HLE::Arm64ECIndirectTargetKind;
    if (!InvalidationTracker) {
      return {Kind::Deferred};
    }

    if ((NativeECAddress & 3ULL) != 0 || NativeECAddress < 4 || NativeECAddress >= (1ULL << 47) || !RtlIsEcCode(NativeECAddress)) {
      return {Kind::Uncacheable};
    }

    const auto EnsureTrackedReadOnlyExec = [](uint64_t Addr) -> bool {
      const auto Range = InvalidationTracker->QueryExecutableRange(Addr);
      return Range.Size != 0 && !Range.Writable;
    };

    // Case B: Verified ARM64EC fast leaf (Direct0Arg, Direct1Arg, FastQPC, EnterCS/LeaveCS, SRWLock).
    const auto LeafKind = ::ClassifyArm64ECFastLeaf(NativeECAddress);
    if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) {
      if (!::IsArm64ECFastLeafPermanentlyRevoked(NativeECAddress)) {
        // Registration or revival was transiently deferred (ThreadCreationMutex busy); retry later.
        return {Kind::Deferred};
      }
      // Permanently revoked fast leaf: fall through to Case A/C entry-thunk resolution.
    } else if (LeafKind != FEXCore::HLE::Arm64ECFastLeafKind::None) {
      const uint32_t BodySize = ::LookupArm64ECFastLeafBodySize(NativeECAddress);
      if (!EnsureTrackedReadOnlyExec(NativeECAddress)) {
        return {Kind::Uncacheable};
      }
      if (BodySize > 1 && (((NativeECAddress + (BodySize - 1)) >> 12) != (NativeECAddress >> 12))) {
        if (!EnsureTrackedReadOnlyExec(NativeECAddress + (BodySize - 1))) {
          return {Kind::Uncacheable};
        }
      }
      return {Kind::FastLeaf, LeafKind, 0, BodySize};
    }

    // Require both [NativeECAddress - 4, NativeECAddress) and [NativeECAddress, NativeECAddress + 4)
    // to lie in committed PAGE_EXECUTE_READ MEM_IMAGE memory (exact equality rejects PAGE_GUARD
    // and writable/JIT pages).
    const uint64_t CapturedNoFPEpoch = NoFPMemoryMutationEpoch.load(std::memory_order_acquire);
    MEMORY_BASIC_INFORMATION TargetInfo {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress - 4), &TargetInfo, sizeof(TargetInfo)) ||
        TargetInfo.State != MEM_COMMIT || TargetInfo.Type != MEM_IMAGE || TargetInfo.Protect != PAGE_EXECUTE_READ ||
        !TargetInfo.AllocationBase) {
      return {Kind::Uncacheable};
    }
    const uintptr_t TargetRegionEnd = reinterpret_cast<uintptr_t>(TargetInfo.BaseAddress) + TargetInfo.RegionSize;
    if (NativeECAddress + 4 > TargetRegionEnd) {
      // Handle rare page-boundary split where NativeECAddress - 4 and NativeECAddress are in
      // adjacent PAGE_EXECUTE_READ regions of the same image.
      if (NativeECAddress > TargetRegionEnd) {
        return {Kind::Uncacheable};
      }
      MEMORY_BASIC_INFORMATION EntryInfo {};
      if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress), &EntryInfo, sizeof(EntryInfo)) || EntryInfo.State != MEM_COMMIT ||
          EntryInfo.Type != MEM_IMAGE || EntryInfo.Protect != PAGE_EXECUTE_READ ||
          EntryInfo.AllocationBase != TargetInfo.AllocationBase) {
        return {Kind::Uncacheable};
      }
      const uintptr_t EntryRegionEnd = reinterpret_cast<uintptr_t>(EntryInfo.BaseAddress) + EntryInfo.RegionSize;
      if (NativeECAddress + 4 > EntryRegionEnd) {
        return {Kind::Uncacheable};
      }
    }

    if (!EnsureTrackedReadOnlyExec(NativeECAddress - 4)) {
      return {Kind::Uncacheable};
    }
    if (((NativeECAddress - 4) >> 12) != (NativeECAddress >> 12) && !EnsureTrackedReadOnlyExec(NativeECAddress)) {
      return {Kind::Uncacheable};
    }

    int32_t RawWord {};
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&RawWord, reinterpret_cast<const void*>(NativeECAddress - 4), sizeof(RawWord)) !=
        sizeof(RawWord)) {
      return {Kind::Uncacheable};
    }

    if (RawWord == 0) {
      return {Kind::Uncacheable};
    }

    // Case C: Return to an ARM64EC exit thunk (`blr x16` == 0xd63f0200 at [NativeECAddress - 4]).
    if (static_cast<uint32_t>(RawWord) == 0xd63f0200U) {
      return {Kind::ExitThunkReturn, FEXCore::HLE::Arm64ECFastLeafKind::None, 0, 4};
    }

    // Case A: Standard ARM64EC entry-thunk export.
    const int64_t Offset = static_cast<int64_t>(RawWord) & ~int64_t {3};
    const uint64_t EntryThunk = NativeECAddress + static_cast<uint64_t>(Offset);
    if (EntryThunk == NativeECAddress || (EntryThunk & 3ULL) != 0 || EntryThunk >= (1ULL << 47) || !RtlIsEcCode(EntryThunk)) {
      return {Kind::Uncacheable};
    }

    MEMORY_BASIC_INFORMATION ThunkInfo {};
    const uintptr_t TargetRegionBase = reinterpret_cast<uintptr_t>(TargetInfo.BaseAddress);
    if (EntryThunk >= TargetRegionBase && EntryThunk + 4 <= TargetRegionEnd) {
      ThunkInfo = TargetInfo;
    } else {
      if (!::VirtualQuery(reinterpret_cast<LPCVOID>(EntryThunk), &ThunkInfo, sizeof(ThunkInfo)) || ThunkInfo.State != MEM_COMMIT ||
          ThunkInfo.Type != MEM_IMAGE || ThunkInfo.Protect != PAGE_EXECUTE_READ || ThunkInfo.AllocationBase != TargetInfo.AllocationBase) {
        return {Kind::Uncacheable};
      }
      const uintptr_t ThunkRegionEnd = reinterpret_cast<uintptr_t>(ThunkInfo.BaseAddress) + ThunkInfo.RegionSize;
      if (EntryThunk + 4 > ThunkRegionEnd) {
        return {Kind::Uncacheable};
      }
    }

    if (!EnsureTrackedReadOnlyExec(EntryThunk)) {
      return {Kind::Uncacheable};
    }

    // Attempt AutoDirectLeaf promotion (routes through CallRetStack-popping DirectCallECLeaf0/1Arg)
    // and ExitFunctionECFused promotion (routes through fused `.seh_proc` bridge) for verified
    // standard integer/void `$ientry_thunk`s (e.g. DX12/COM vtable methods).
    const auto Analysis = AnalyzeEntryThunkTarget(/*BlockEntry=*/0, NativeECAddress, EntryThunk, TargetInfo, ThunkInfo,
                                                  /*CrossImage=*/false, /*TrackIndirectExecPages=*/true, CapturedNoFPEpoch);
    if (Analysis.LockContended) {
      return {Kind::Deferred};
    }
    if (IsDirectLeafKind(Analysis.AutoLeafKind)) {
      const uint32_t BodySize = Analysis.AutoLeafBodySize ? Analysis.AutoLeafBodySize : 4U;
      if (BodySize <= 1 || (((NativeECAddress + (BodySize - 1)) >> 12) == (NativeECAddress >> 12)) ||
          EnsureTrackedReadOnlyExec(NativeECAddress + (BodySize - 1))) {
        return {Kind::FastLeaf, Analysis.AutoLeafKind, 0, BodySize};
      }
    }
    if (Analysis.FusedKind != FEXCore::Arm64ECStandardEntryThunkKind::None) {
      return {
        .Kind = Kind::DirectEntryThunk,
        .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::None,
        .EntryThunk = EntryThunk,
        .NativeBodySize = 4,
        .FusedKind = Analysis.FusedKind,
        .EntryThunkVerifiedBytes = Analysis.EntryThunkVerifiedBytes,
        .GotSlotAddress = Analysis.GotSlotAddress,
        .ExtraTrackedPageCount = Analysis.ExtraTrackedPageCount,
        .ExtraTrackedPages = Analysis.ExtraTrackedPages,
      };
    }

    return {Kind::DirectEntryThunk, FEXCore::HLE::Arm64ECFastLeafKind::None, EntryThunk, 4};
  }
};
} // namespace Exception

extern "C" void SyncThreadContext(CONTEXT* Context) {
  ProcessPendingCrossProcessEmulatorWork();
  auto* Thread = GetCPUArea().ThreadState();
  if (Thread->CurrentFrame->AFPActive != 0) {
    Thread->CurrentFrame->AFPActive = 0;
    FEX::Windows::ARM64EC::ClearLiveHardwareAFPBits();
  }
  // All other EFlags bits are lost when converting to/from an ARM64EC context, so merge them in from the current JIT state.
  // This is advisable over dropping their values as thread suspend/resume uses this function, and that can happen at any point in guest code.
  static constexpr uint32_t ECValidEFlagsMask {(1U << FEXCore::X86State::RFLAG_OF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) |
                                               (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) |
                                               (1U << FEXCore::X86State::RFLAG_TF_RAW_LOC)};

  uint32_t StateEFlags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
  Context->EFlags = (Context->EFlags & ECValidEFlagsMask) | (StateEFlags & ~ECValidEFlagsMask);
  Exception::LoadStateFromECContext(Thread, *Context);
}

FEX_DEFINE_WINE_APFLG_CPSR_PROBE(ProbeWineAPFLGCPSR, "\"#NtContinueNative\"")

NTSTATUS ProcessInit() {
  if (!InitSyscalls()) {
    return STATUS_NOT_SUPPORTED;
  }

  FEX::Windows::InitCRTProcess();
  FEX::Windows::SetupThreadHandlers();
  const auto ExecutablePath = FEX::Windows::GetExecutableFilePath();
  AppConfigName = FEX::Windows::BaseName(ExecutablePath);
  FEX::Config::LoadConfig(AppConfigName, _environ, FEX::ReadPortabilityInformation());
  FEXCore::Config::ReloadMetaLayer();
  FEX::Windows::Logging::Init();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, ExecutablePath);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, AppConfigName);

  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");

  FEXCore::Profiler::Init("", "");

  SignalDelegator = fextl::make_unique<FEX::DummyHandlers::DummySignalDelegator>();
  SyscallHandler = fextl::make_unique<Exception::ECSyscallHandler>();

  const auto NtDll = GetModuleHandleW(L"ntdll.dll");
  const bool IsWine = !!GetProcAddress(NtDll, "wine_get_version");
  OvercommitTracker.emplace(IsWine);

  FEX::Windows::SetupEnvironmentVariableValues(NtDll);

  FEX::Windows::Allocator::SetupHooks(NtDll);
  FEX::Windows::UnixLib::Init(NtDll);
  if (FEX::Windows::UnixLib::Available()) {
    FEXCore::DiskCache::SetFileMapper(FEX::Windows::UnixLib::MapFile, FEX::Windows::UnixLib::UnmapFile,
                                      FEX::Windows::UnixLib::AdviseRandomAccess);
  }

  bool SupportsAPFLG = false;
  bool AllowFastRetToEntry = false;
  {
    auto HostFeatures = FEX::Windows::CPUFeatures::FetchHostFeatures(IsWine, FEXCore::HostFeatures::HostTypeEnum::Arm64ec,
                                                                     FEX::Windows::UnixLib::GetPID(), ProbeWineAPFLGCPSR);
    HostSupportsAVX = HostFeatures.SupportsAVX();
    SupportsAPFLG = HostFeatures.SupportsAPFLG;
    AllowFastRetToEntry = !HostFeatures.SupportsSVE() && (!HostFeatures.SupportsAFP || HostFeatures.ProcessFeatures.LazyAFP);
    FEX_CONFIG_OPT(TSOEnabled, TSOENABLED);
    if (TSOEnabled() && FEX::Windows::UnixLib::TryEnableHardwareTSO()) {
      HostFeatures.SupportsHardwareTSO = true;
    }
    LogMan::Msg::IFmt("FEX: ARM64EC features: UnixLib={} HardwareTSO={} APFLG={} AFP={} LazyAFP={} RPRES={} FlagM2={} ECV={} "
                      "FastRetToEntry={}",
                      FEX::Windows::UnixLib::Available(), HostFeatures.SupportsHardwareTSO, HostFeatures.SupportsAPFLG,
                      HostFeatures.SupportsAFP, HostFeatures.ProcessFeatures.LazyAFP, HostFeatures.SupportsRPRES,
                      HostFeatures.SupportsFlagM2, HostFeatures.SupportsECV, AllowFastRetToEntry);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
  }

  CTX->SetSignalDelegator(SignalDelegator.get());
  CTX->SetSyscallHandler(SyscallHandler.get());
  CTX->InitCore();
  // Enable RetToEntryThunk CallRetStack-first fast return only when FillSpecialRegs is a no-op
  // (no SVE predicates, no eager FPCR write) and guest RSP matches Module.S's x23 mapping.
  if (AllowFastRetToEntry && SignalDelegator->GetConfig().SRAGPRMapping[FEXCore::X86State::REG_RSP] == 23) {
    RetToEntryFastReturnEnabled = 1;
  }
  Exception::HandlerConfig.emplace(*CTX);
  InvalidationTracker.emplace(*CTX, Threads);
  ImageTracker.emplace(*CTX, false);

  auto MainModule = reinterpret_cast<__TEB*>(NtCurrentTeb())->Peb->ImageBaseAddress;
  HandleImageMap(reinterpret_cast<uint64_t>(MainModule), true);

  HandleImageMap(NtDllBase);

  InitArm64ECFastLeaves(NtDll);

  CPUFeatures.emplace(*CTX, SupportsAPFLG);

  X64ReturnInstr = ::VirtualAlloc(nullptr, FEXCore::Utils::FEX_PAGE_SIZE, MEM_COMMIT | MEM_TOP_DOWN, PAGE_EXECUTE_READWRITE);
  InvalidationTracker->HandleMemoryProtectionNotification(reinterpret_cast<uint64_t>(X64ReturnInstr), FEXCore::Utils::FEX_PAGE_SIZE,
                                                          PAGE_EXECUTE_READ);
  *reinterpret_cast<uint8_t*>(X64ReturnInstr) = 0xc3;

  const uintptr_t KiUserExceptionDispatcherFFS = reinterpret_cast<uintptr_t>(GetProcAddress(NtDll, "KiUserExceptionDispatcher"));
  Exception::KiUserExceptionDispatcher = NtDllRedirectionLUT[KiUserExceptionDispatcherFFS - NtDllBase] + NtDllBase;

  FEX_CONFIG_OPT(ProfileStats, PROFILESTATS);
  FEX_CONFIG_OPT(StartupSleep, STARTUPSLEEP);
  FEX_CONFIG_OPT(StartupSleepProcName, STARTUPSLEEPPROCNAME);

  if (IsWine && ProfileStats()) {
    StatAllocHandler = fextl::make_unique<FEX::Windows::StatAlloc>(FEXCore::SHMStats::AppType::WIN_ARM64EC);
  }

  if (StartupSleep() && (StartupSleepProcName().empty() || AppConfigName == StartupSleepProcName())) {
    LogMan::Msg::IFmt("[{}][{}] Sleeping for {} seconds", GetCurrentProcessId(), AppConfigName, StartupSleep());
    std::this_thread::sleep_for(std::chrono::seconds(StartupSleep()));
  }

  return STATUS_SUCCESS;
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
      // Waited on with the lock released, when the thread may already have freed its FrontendThreadData in ThreadTerm.
      return FEX::Windows::DupHandle(*ThreadHandle, THREAD_GET_CONTEXT);
    },
    [](const FEX::Windows::ScopedHandle& ThreadHandle) {
      // This will wait for the thread to be suspended. SuspendCount may saturate to max, but we don't care here.
      CONTEXT TmpContext;
      TmpContext.ContextFlags = CONTEXT_CONTROL;
      NtGetContextThread(*ThreadHandle, &TmpContext);
    });
}

void ProcessTerm(HANDLE Handle, BOOL After, NTSTATUS Status) {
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

class ScopedCallbackDisable {
private:
  bool Prev;

public:
  ScopedCallbackDisable() {
    const auto CPUArea = GetCPUArea();
    Prev = CPUArea.Area->InSyscallCallback;
    CPUArea.Area->InSyscallCallback = true;
  }

  ~ScopedCallbackDisable() {
    GetCPUArea().Area->InSyscallCallback = Prev;
  }
};

namespace Exception {
static bool DropStaleNoExecBlock(FEXCore::Core::CpuStateFrame* Frame) {
  const auto& Fault = Frame->SynchronousFaultData;
  if (!Fault.FaultToTopAndGeneratedException || Fault.Signal != FEXCore::Core::FAULT_SIGSEGV ||
      Fault.TrapNo != FEXCore::X86State::X86_TRAPNO_PF) {
    return false;
  }
  ScopedCallbackDisable guard;
  std::scoped_lock Lock(ThreadCreationMutex);
  return InvalidationTracker && InvalidationTracker->HandleStaleExecuteFault(Frame);
}
} // namespace Exception

// Returns true if exception dispatch should be halted and the execution context restored to NativeContext
bool ResetToConsistentStateImpl(const ThreadCPUArea CPUArea, EXCEPTION_RECORD* Exception, CONTEXT* GuestContext, ARM64_NT_CONTEXT* NativeContext) {
  auto Thread = CPUArea.ThreadState();
  FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedSignalTime);
  LogMan::Msg::DFmt("Exception: Code: {:X} Address: {:X}", Exception->ExceptionCode, reinterpret_cast<uintptr_t>(Exception->ExceptionAddress));

  if (NativeContext->Pc == reinterpret_cast<uint64_t>(&ExitFunctionSuspendPoint)) {
    // A suspend interrupt can occur in ExitFunctionEC before InSimulation is unset and set SuspendDoorbell. If this
    // occurs then it is still our duty to cooperatively suspend with an appropriate context. To support this, after
    // unsetting InSimulation a brk #0xCAFE instruction will be raised that we can handle here.
    NativeContext->Pc = reinterpret_cast<uintptr_t>(&ExitFunctionSuspendResumePoint); // Jump to the suspend resume point.
    *CPUArea.Area->SuspendDoorbell = 0;
    return true;
  }

  std::optional<bool> CachedIsJIT;
  const auto GetIsJIT = [&]() -> bool {
    if (!CachedIsJIT) {
      CachedIsJIT = CTX->IsAddressInCodeBuffer(Thread, NativeContext->Pc);
    }
    return *CachedIsJIT;
  };
  std::optional<uint64_t> CachedRestoredRIP;
  const auto TryReplayFastLeaf = [&]() -> bool {
    if (FEXCore::TryReplayArm64ECFastLeafFault(SignalDelegator->GetConfig().Arm64ECFastLeaves, NativeContext->Pc, NativeContext->Lr,
                                               NativeContext->X0, NativeContext->X9, NativeContext->X17, NativeContext->X13,
                                               NativeContext->X14, Thread->CurrentFrame->State.callret_sp, CPUArea.Area->InSimulation != 0,
                                               IsPcInRegisteredDirectLeaf)) {
      return true;
    }

    if (FastQPCNativeECAddrCount.load(std::memory_order_acquire) != 0 && CPUArea.Area->InSimulation != 0 && GetIsJIT()) {
      if (!CachedRestoredRIP) {
        CachedRestoredRIP = CTX->RestoreRIPFromHostPC(Thread, NativeContext->Pc);
      }
      if (const uint64_t QpcNativeAddr = MatchFastQPCNativeECAddr(*CachedRestoredRIP);
          QpcNativeAddr != 0 && FEXCore::TryReplayArm64ECInlineQPCFault(SignalDelegator->GetConfig().Arm64ECFastLeaves, NativeContext->Pc,
                                                                        NativeContext->X9, *CachedRestoredRIP, QpcNativeAddr, true, true)) {
        return true;
      }
    }

    return false;
  };

  if (Exception->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
    const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);

    if (FEX::Windows::CallRetStack::HandleAccessViolation(Thread, FaultAddress, NativeContext->X17)) {
      return true;
    }

    if (FEX::Windows::JITGuardPage::HandleJITGuardPage(Thread, reinterpret_cast<void*>(FaultAddress), NativeContext->X,
                                                       reinterpret_cast<__uint128_t*>(NativeContext->V), &NativeContext->Pc)) {
      return true;
    }

    if (TryReplayFastLeaf()) {
      return true;
    }

    if (InvalidationTracker && InvalidationTracker->MayBeRWXFault(FaultAddress)) {
      std::scoped_lock Lock(ThreadCreationMutex);
      if (InvalidationTracker->HandleRWXAccessViolation(Thread, NativeContext->Pc, FaultAddress)) {
        FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSMCCount, 1);
        const uint64_t SMCPageSize = InvalidationTracker->GetHostPageSize();
        const uint64_t FaultBase = FaultAddress & ~(SMCPageSize - 1ULL);
        if (GetIsJIT() && !CTX->IsCurrentBlockSingleInst(Thread, NativeContext->Pc) &&
            CTX->IsAddressInCurrentBlock(Thread, NativeContext->Pc, FaultBase, SMCPageSize)) {
          // If we are not patching ourself (single inst block case) and potentially patching the current block, this is inline SMC. Reconstruct the current context (before the SMC write) then single step the write to reduce it to regular SMC.
          Exception::ReconstructThreadState(Thread, *NativeContext, CachedRestoredRIP);
          FEX::Windows::ARM64EC::ClearLazyAFPStateOnJITExit(NativeContext->Fpcr, Thread->CurrentFrame->AFPActive);
          LogMan::Msg::DFmt("Handled inline self-modifying code: pc: {:X} rip: {:X} fault: {:X}", NativeContext->Pc,
                            Thread->CurrentFrame->State.rip, FaultAddress);
          NativeContext->Pc = CPUArea.DispatcherLoopTopEnterECFillSRA();
          NativeContext->Sp = CPUArea.EmulatorStackBase();
          NativeContext->X11 = 1;                                        // Set ENTRY_FILL_SRA_SINGLE_INST_REG to force a single step
          NativeContext->X17 = reinterpret_cast<uint64_t>(CPUArea.Area); // Set EC_ENTRY_CPUAREA_REG
        } else {
          LogMan::Msg::DFmt("Handled self-modifying code: pc: {:X} fault: {:X}", NativeContext->Pc, FaultAddress);
        }

        return true;
      }
    }
  }

  if ((Exception->ExceptionCode == EXCEPTION_DATATYPE_MISALIGNMENT || Exception->ExceptionCode == EXCEPTION_GUARD_PAGE ||
       Exception->ExceptionCode == EXCEPTION_IN_PAGE_ERROR) &&
      TryReplayFastLeaf()) {
    // Windows/Wine strips one-shot PAGE_GUARD before dispatching EXCEPTION_GUARD_PAGE.
    // Re-arm PAGE_GUARD on the faulting page before replaying into native ARM64EC code so the
    // native function re-raises EXCEPTION_GUARD_PAGE with valid PE .pdata SEH metadata instead of
    // silently succeeding on the newly-unguarded page.
    if (Exception->ExceptionCode == EXCEPTION_GUARD_PAGE && Exception->NumberParameters >= 2) {
      const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);
      MEMORY_BASIC_INFORMATION Info {};
      if (NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(FaultAddress), MemoryBasicInformation, &Info, sizeof(Info),
                               nullptr) == STATUS_SUCCESS &&
          Info.Protect != 0 && !(Info.Protect & (PAGE_GUARD | PAGE_NOACCESS))) {
        void* ProtAddress = reinterpret_cast<void*>(FaultAddress & FEXCore::Utils::FEX_PAGE_MASK);
        SIZE_T ProtSize = FEXCore::Utils::FEX_PAGE_SIZE;
        ULONG OldProt {};
        NtProtectVirtualMemoryNative(NtCurrentProcess(), &ProtAddress, &ProtSize, Info.Protect | PAGE_GUARD, &OldProt);
      }
    }
    return true;
  }

  const bool IsJIT = GetIsJIT();
  if (Exception->ExceptionCode == EXCEPTION_DATATYPE_MISALIGNMENT && Exception::HandleUnalignedAccess(CPUArea, *NativeContext, IsJIT)) {
    LogMan::Msg::DFmt("Handled unaligned atomic: new pc: {:X}", NativeContext->Pc);
    return true;
  }

  if (NativeContext->Pc == reinterpret_cast<uint64_t>(&FEXCore::Assert::ForcedAssert)) {
    LogMan::Msg::DFmt("FEX: Forced assert");
    NtTerminateProcess(NtCurrentProcess(), 0x42);
  }

  const bool IsDispatcher = IsDispatcherAddress(NativeContext->Pc);
  if (!FEX::Windows::ARM64EC::ShouldClearLazyAFPOnExceptionExit(IsJIT, IsDispatcher)) {
    if (FEX::Windows::ARM64EC::ShouldClearLazyAFPOnNoFPLeafException(IsJIT, IsDispatcher, Thread->CurrentFrame->AFPActive)) {
      FEX::Windows::ARM64EC::ClearLazyAFPStateOnJITExit(NativeContext->Fpcr, Thread->CurrentFrame->AFPActive);
      FEX::Windows::ARM64EC::ClearLiveHardwareAFPBits();
    }
    LogMan::Msg::DFmt("Passing through exception");
    return false;
  }

  // The JIT (in CompileBlock) emits code to check the suspend doorbell at the start of every block, and run the following instruction if it is set:
  static constexpr uint32_t SuspendTrapMagic {0xD4395FC0}; // brk #0xCAFE
  if (Exception->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION && *reinterpret_cast<uint32_t*>(NativeContext->Pc) == SuspendTrapMagic) {
    Exception::ReconstructThreadState(Thread, *NativeContext);
    Exception::StoreStateToPackedECContext(Thread, NativeContext->Fpcr, NativeContext->Fpsr, *NativeContext);
    LogMan::Msg::DFmt("Suspending: RIP: {:X} SP: {:X}", NativeContext->Pc, NativeContext->Sp);
    CPUArea.Area->InSimulation = 0;
    *CPUArea.Area->SuspendDoorbell = 0;
    return true;
  }

  if (IsEmulatorStackAddress(CPUArea, reinterpret_cast<uint64_t>(__builtin_frame_address(0)))) {
    Exception::RethrowGuestException(Thread, *Exception, *NativeContext, CachedRestoredRIP);
    LogMan::Msg::DFmt("Rethrowing onto guest stack: {:X}", NativeContext->Sp);
    return true;
  } else {
    // Exiting JIT/dispatcher simulation on unexpected exception: clear FEX's AFP bits and tracking flag.
    FEX::Windows::ARM64EC::ClearLazyAFPStateOnJITExit(NativeContext->Fpcr, Thread->CurrentFrame->AFPActive);
    LogMan::Msg::EFmt("Unexpected exception in JIT code on guest stack");
    return false;
  }
}

NTSTATUS ResetToConsistentState(EXCEPTION_RECORD* Exception, CONTEXT* GuestContext, ARM64_NT_CONTEXT* NativeContext) {
  if (const auto CPUArea = GetCPUArea(); CPUArea.Area && CPUArea.ThreadState()) {
    if (auto* FrontendData = GetFrontendThreadData(CPUArea.ThreadState());
        FrontendData && FrontendData->PendingConsistentException.ConsumeIfMatch(NativeContext->Pc, NativeContext->Sp, Exception->ExceptionCode)) {
      CPUArea.Area->InSimulation = false;
      CPUArea.Area->InSyscallCallback = false;
      return STATUS_SUCCESS;
    }
  }

  if (FEX::Windows::CPUFeatures::HandleAPFLGProbeException(
        Exception, NativeContext, [](ARM64_NT_CONTEXT* Context, BOOLEAN Alert) { return NtContinueNative(Context, Alert); })) {
    return STATUS_SUCCESS;
  }

  bool Cont {};
  if (Exception->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
    const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);

    if (OvercommitTracker) {
      {
        ScopedCallbackDisable guard;
        Cont = OvercommitTracker->HandleAccessViolation(FaultAddress);
      }
      if (Cont) {
        NtContinueNative(NativeContext, false);
      }
    }
  }

  // Any exception, as the memory can be a guard page or a file that got shorter. This must not take a lock: the read can hold some.
  if (FEXCore::FaultSafeGuestRead::TryHandleFault(NativeContext->Pc, NativeContext->X0, NativeContext->Lr)) {
    NtContinueNative(NativeContext, false);
  }

  const auto CPUArea = GetCPUArea();
  if (!CPUArea.ThreadState()) {
    return STATUS_SUCCESS;
  }

  {
    ScopedCallbackDisable guard;
    Cont = ResetToConsistentStateImpl(CPUArea, Exception, GuestContext, NativeContext);
  }

  if (Cont) {
    NtContinueNative(NativeContext, false);
  }

  // TODO: These are super incorrect for debug registers.
  if constexpr (false) {
    auto Thread = CPUArea.ThreadState();
    auto& State = Thread->CurrentFrame->State;

    if ((GuestContext->ContextFlags & CONTEXT_DEBUG_REGISTERS) == CONTEXT_DEBUG_REGISTERS) {
      // If any of the debug register state changed then we need to invalidate.
      const bool Dr0Changed = (GuestContext->Dr0 != State.Dr[0]) || ((GuestContext->Dr7 ^ State.Dr7) & ((0b1111 << 16) | (0b11 << 0)));
      const bool Dr1Changed = (GuestContext->Dr1 != State.Dr[1]) || ((GuestContext->Dr7 ^ State.Dr7) & ((0b1111 << 20) | (0b11 << 2)));
      const bool Dr2Changed = (GuestContext->Dr2 != State.Dr[2]) || ((GuestContext->Dr7 ^ State.Dr7) & ((0b1111 << 24) | (0b11 << 4)));
      const bool Dr3Changed = (GuestContext->Dr3 != State.Dr[3]) || ((GuestContext->Dr7 ^ State.Dr7) & ((0b1111 << 28) | (0b11 << 6)));

      if (Dr0Changed || Dr1Changed || Dr2Changed || Dr3Changed) {
        std::scoped_lock Lock(ThreadCreationMutex);
        // Need to clear both context and state addresses if changed.
        // Only if the BP type was instruction class.
        if (Dr0Changed) {
          if (GuestContext->Dr0 && ((GuestContext->Dr7 >> 16) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(GuestContext->Dr0, 8, false);
          }

          if (State.Dr[0] && ((State.Dr7 >> 16) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[0], 8, false);
          }
        }
        if (Dr1Changed) {
          if (GuestContext->Dr1 && ((GuestContext->Dr7 >> 20) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(GuestContext->Dr1, 8, false);
          }

          if (State.Dr[1] && ((State.Dr7 >> 20) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[1], 8, false);
          }
        }
        if (Dr2Changed) {
          if (GuestContext->Dr2 && ((GuestContext->Dr7 >> 24) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(GuestContext->Dr2, 8, false);
          }

          if (State.Dr[2] && ((State.Dr7 >> 24) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[2], 8, false);
          }
        }
        if (Dr3Changed) {
          if (GuestContext->Dr3 && ((GuestContext->Dr7 >> 28) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(GuestContext->Dr3, 8, false);
          }

          if (State.Dr[3] && ((State.Dr7 >> 28) & 0b11) == 0) {
            InvalidationTracker->InvalidateAlignedInterval(State.Dr[3], 8, false);
          }
        }
      }

      // Update context now that we have invalidated.
      State.Dr[0] = GuestContext->Dr0;
      State.Dr[1] = GuestContext->Dr1;
      State.Dr[2] = GuestContext->Dr2;
      State.Dr[3] = GuestContext->Dr3;
      State.Dr6 = GuestContext->Dr6;
      State.Dr7 = GuestContext->Dr7;
    }
  }

  CPUArea.Area->InSimulation = false;
  CPUArea.Area->InSyscallCallback = false;
  return STATUS_SUCCESS;
}

void NotifyMemoryAlloc(void* Address, SIZE_T Size, ULONG Type, ULONG Prot, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetCPUArea().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  // MEM_RESET(_UNDO) ignores the passed permissions
  const bool ProtIgnored = (Type & (MEM_RESET | MEM_RESET_UNDO)) != 0;
  auto& Mode = GetFrontendThreadData(ThreadState)->AllocNotifyMode;
  if (!After) {
    Mode = MemoryNotify.BeginAlloc(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), Prot, ProtIgnored);
  } else {
    MemoryNotify.EndAlloc(*InvalidationTracker, Mode, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), Prot,
                          !Status && !ProtIgnored);
  }
}

void NotifyMemoryFree(void* Address, SIZE_T Size, ULONG FreeType, BOOL After, NTSTATUS Status) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }

  if (!After) {
    MemoryNotify.BeginFree();
  } else {
    const auto Addr = reinterpret_cast<uint64_t>(Address);
    const auto Len = static_cast<uint64_t>(Size);
    MemoryNotify.EndFree(*InvalidationTracker, Addr, Len, !Status);
    if (!Status && Addr && Len && (HasTrackedFastLeafIatOverlap(Addr, Len) || MayOverlapFusedNonExecPages(Addr, Len))) {
      std::scoped_lock Lock(ThreadCreationMutex);
      NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
      RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
      RevokeFusedEntriesInRangeLocked(Addr, Len, 0);
      RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, 0);
    }
  }
}

void NotifyMemoryProtect(void* Address, SIZE_T Size, ULONG NewProt, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetCPUArea().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  auto& Mode = GetFrontendThreadData(ThreadState)->ProtectNotifyMode;
  if (!After) {
    if (Addr && Len && (HasTrackedFastLeafIatOverlap(Addr, Len) || MayOverlapFusedNonExecPages(Addr, Len))) {
      MemoryNotify.LockExclusive();
      Mode = FEX::Windows::MemoryNotifyLock<std::recursive_mutex>::Mode::Exclusive;
    } else {
      Mode = MemoryNotify.BeginProtect(*InvalidationTracker, Addr, Len, NewProt);
    }
  } else {
    const bool WasShared = (Mode == FEX::Windows::MemoryNotifyLock<std::recursive_mutex>::Mode::Shared);
    bool RanOnApply = false;
    MemoryNotify.EndProtect(*InvalidationTracker, Mode, Addr, Len, NewProt, !Status, [&] {
      RanOnApply = true;
      NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
      if (NewProt == PAGE_EXECUTE_READ) {
        ReviveArm64ECFastLeavesInRangeLocked(Addr, Len);
      } else {
        RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
      }
      RevokeFusedEntriesInRangeLocked(Addr, Len, NewProt);
      RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, NewProt);
    });
    if (!Status && Addr && Len) {
      const bool IatHit = WasShared && HasTrackedFastLeafIatOverlap(Addr, Len);
      const bool FusedHit = !RanOnApply && MayOverlapFusedNonExecPages(Addr, Len);
      if (IatHit || FusedHit) {
        std::scoped_lock Lock(ThreadCreationMutex);
        NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
        if (IatHit) {
          if (NewProt == PAGE_EXECUTE_READ) {
            ReviveArm64ECFastLeavesInRangeLocked(Addr, Len);
          } else {
            RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
          }
        }
        if (FusedHit) {
          RevokeFusedEntriesInRangeLocked(Addr, Len, NewProt);
          RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, NewProt);
        }
      } else if (!RanOnApply) {
        // Mode::Shared non-exec protection transitions (e.g. an RO-IAT page not yet in
        // FusedNoFPNonExecPageBloom or transitioning RW <-> RO) must still invalidate
        // NoFPVerifyCache so neither positive nor negative cached results go stale.
        NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
      }
    }
  }
}

NTSTATUS NotifyMapViewOfSection(void* Unk1, void* Address, void* Unk2, SIZE_T Size, ULONG AllocType, ULONG Prot) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return STATUS_SUCCESS;
  }

  // Exclusive: a free's after-hook for this range may still be pending.
  MemoryNotify.LockExclusive();
  HandleImageMap(reinterpret_cast<uint64_t>(Address));
  MemoryNotify.UnlockExclusive();


  return STATUS_SUCCESS;
}

void NotifyUnmapViewOfSection(void* Address, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetCPUArea().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  auto& Mode = GetFrontendThreadData(ThreadState)->UnmapNotifyMode;
  if (!After) {
    Mode = MemoryNotify.BeginUnmap(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), [&] {
      auto [Start, Size] = InvalidationTracker->InvalidateContainingSection(reinterpret_cast<uint64_t>(Address), true);
      if (Size) {
        HandleImageUnmap(Start, Size);
      }
    });
  } else {
    MemoryNotify.EndUnmap(*InvalidationTracker, Mode);
    if (!Status) {
      NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
    }
  }
}

void FlushInstructionCacheHeavy(const void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len) && !HasTrackedFastLeafIatOverlap(Addr, Len) &&
      !MayOverlapFusedNonExecPages(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  RevokeFusedEntriesInRangeLocked(Addr, Len, 0);
  RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, 0);
  InvalidationTracker->InvalidateDataWriteInterval(Addr, Len);
}

void BTCpu64FlushInstructionCache(const void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len) && !HasTrackedFastLeafIatOverlap(Addr, Len) &&
      !MayOverlapFusedNonExecPages(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  RevokeFusedEntriesInRangeLocked(Addr, Len, 0);
  RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, 0);
  InvalidationTracker->InvalidateDataWriteInterval(Addr, Len);
}

void BTCpu64NotifyMemoryDirty(void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len) && !HasTrackedFastLeafIatOverlap(Addr, Len) &&
      !MayOverlapFusedNonExecPages(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  NoFPMemoryMutationEpoch.fetch_add(1, std::memory_order_release);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  RevokeFusedEntriesInRangeLocked(Addr, Len, 0);
  RevokeFusedNoFPEntriesInRangeLocked(Addr, Len, 0);
  InvalidationTracker->InvalidateDataWriteInterval(Addr, Len);
}

void BTCpu64NotifyReadFile(HANDLE Handle, void* Address, SIZE_T Size, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetCPUArea().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  // On file read this can cause JIT code invalidations. FEX previously used to hold locks on `CodeInvalidationMutex` and `ThreadCreationMutex` during
  // this. This was a problem that file reads are blocking and may necessarily never return. A simple unit-test that holds a blocking read, then tries
  // to create threads or JIT code would immediately hang.
  //
  // - PhysX msiexec installer (From Dishonored AppID 205100) did exactly this and hung forever.
  //
  // The alternative approach is to let the read progress as normal and only notify invalidation when the read actually returns. This introduces an
  // unavoidable race which by my logic is fine.
  //
  // 1) If a thread is already jitting code from the address range then in a "real" x86 environment it may see old, new, or a combination of both.
  //   - NtReadFile isn't guaranteed to return new data atomically, in order, or anything of the sort.
  // 2) The calling thread only ever sees the before code, and the after code because `NtReadFile` never leaves "kernel" space before invalidation.
  //
  // The only "gotcha" is that FEX could have write-protected the memory region when a JIT executed the code, and once the `NtReadFile` tries
  // returning data, it faults. This requires coordination between Wine and FEX in order to handle this edge case.
  //
  // Additionally, async reads are still completely untracked with invalidation, which never worked before anyway.

  if (AppConfigName == "P5R.exe") {
    // Use the locking mechanism for (Persona 5 Royal AppID 1687950) which does exactly the problem described above.
    auto& InLockedRWXRead = GetFrontendThreadData(ThreadState)->InLockedRWXRead;
    if (!After) {
      ThreadCreationMutex.lock();
      CTX->GetCodeInvalidationMutex().lock();
      if (InvalidationTracker->BeginUntrackedWriteLocked(reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size))) {
        InLockedRWXRead = true;
      } else {
        CTX->GetCodeInvalidationMutex().unlock();
        ThreadCreationMutex.unlock();
      }
    } else {
      if (InLockedRWXRead) {
        InLockedRWXRead = false;
        CTX->GetCodeInvalidationMutex().unlock();
        ThreadCreationMutex.unlock();
      }
    }

    return;
  }

  if (After && Status == STATUS_SUCCESS) {
    MemoryNotify.NotifyWritten(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size));
  }
}

NTSTATUS ThreadInit() {
  if (CPUFeatures) {
    CPUFeatures->EnableAPFLGForCurrentThread();
  }
  if (CTX && CTX->IsHardwareTSOSupported()) {
    FEX::Windows::UnixLib::TryEnableHardwareTSO();
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  FEX::Windows::InitCRTThread();
  const auto CPUArea = GetCPUArea();

  static constexpr size_t EmulatorStackSize = 0x40000;
  const uint64_t EmulatorStack =
    reinterpret_cast<uint64_t>(::VirtualAlloc(nullptr, EmulatorStackSize, MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN, PAGE_READWRITE));
  CPUArea.EmulatorStackLimit() = EmulatorStack;
  CPUArea.EmulatorStackBase() = EmulatorStack + EmulatorStackSize;

  auto* Thread = CTX->CreateThread();

  // Default segment setup.
  auto Frame = Thread->CurrentFrame;
  auto NewSegments = new FEXCore::Core::CPUState::gdt_segment[32];

  // Setup initial code-segment GDT
  auto& GDT = NewSegments[FEXCore::Core::CPUState::DEFAULT_USER_CS];
  FEXCore::Core::CPUState::SetGDTBase(&GDT, 0);
  FEXCore::Core::CPUState::SetGDTLimit(&GDT, 0xF'FFFFU);
  GDT.L = 1; // L = Long Mode = 64-bit
  GDT.D = 0; // D = Default Operand SIze = Reserved

  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &NewSegments[0];
  // TODO: LDTs are currently unsupported, mirror them to GDT.
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &NewSegments[0];

  Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(GDT);

  FEX::Windows::CallRetStack::InitializeThread(Thread);
  Thread->CurrentFrame->Pointers.ExitFunctionEC = reinterpret_cast<uintptr_t>(&ExitFunctionEC);
  Thread->CurrentFrame->Pointers.ExitFunctionECDirect = reinterpret_cast<uintptr_t>(&ExitFunctionECDirect);
  Thread->ExitFunctionECReturn = reinterpret_cast<uintptr_t>(&ExitFunctionECReturn);
  Thread->CurrentFrame->Pointers.SynchronousExceptionHandler = reinterpret_cast<uintptr_t>(&Exception::SynchronousExceptionHandler);
  CPUArea.StateFrame() = Thread->CurrentFrame;

  uint64_t EnterEC = Thread->CurrentFrame->Pointers.DispatcherLoopTopEnterEC;
  CPUArea.DispatcherLoopTopEnterEC() = EnterEC;

  uint64_t EnterECFillSRA = Thread->CurrentFrame->Pointers.DispatcherLoopTopEnterECFillSRA;
  CPUArea.DispatcherLoopTopEnterECFillSRA() = EnterECFillSRA;

  CPUArea.ContextAmd64() = {.ContextFlags = CONTEXT_CONTROL | CONTEXT_SEGMENTS | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT | CONTEXT_DEBUG_REGISTERS,
                            .AMD64_SegCs = (FEXCore::Core::CPUState::DEFAULT_USER_CS << 3) | 3,
                            .AMD64_SegDs = 0x2b,
                            .AMD64_SegEs = 0x2b,
                            .AMD64_SegFs = 0x53,
                            .AMD64_SegGs = 0x2b,
                            .AMD64_SegSs = 0x2b,
                            .AMD64_EFlags = 0x202,
                            .AMD64_MxCsr = 0x1f80,
                            .AMD64_MxCsr_copy = 0x1f80,
                            .AMD64_ControlWord = 0x27f};
  Exception::LoadStateFromECContext(Thread, CPUArea.ContextAmd64().AMD64_Context);

  Thread->FrontendPtr =
    new FrontendThreadData(FEX::Windows::DupHandle(GetCurrentThread(), THREAD_QUERY_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT));

  {
    auto ThreadTID = GetCurrentThreadId();
    Threads.emplace(ThreadTID, Thread);
    // Apply fast-leaf and fused-entry pointers under ThreadCreationMutex alongside Threads.emplace
    // so a concurrent revoke can never miss this thread or leave it with stale fast pointers.
    ApplyFastLeafPointersToFrame(Thread->CurrentFrame);
    ApplyFusedEntryPointersToThread(Thread);
    if (StatAllocHandler) {
      Thread->ThreadStats = StatAllocHandler->AllocateSlot(ThreadTID);
    }
  }

  CPUArea.ThreadState() = Thread;
  CPUArea.Area->SuspendDoorbell = reinterpret_cast<ULONG*>(&Thread->CurrentFrame->SuspendDoorbell);
  return STATUS_SUCCESS;
}

NTSTATUS ThreadTerm(HANDLE Thread, LONG ExitCode) {
  if (!FEX::Windows::ValidateHandleAccess(Thread, THREAD_TERMINATE)) {
    return STATUS_ACCESS_DENIED;
  }

  auto ThreadDup = FEX::Windows::DupHandle(Thread, THREAD_QUERY_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT);

  THREAD_BASIC_INFORMATION Info;
  if (auto Err = NtQueryInformationThread(*ThreadDup, ThreadBasicInformation, &Info, sizeof(Info), nullptr); Err) {
    return Err;
  }

  const auto ThreadTID = reinterpret_cast<uint64_t>(Info.ClientId.UniqueThread);
  bool Self = ThreadTID == GetCurrentThreadId();
  if (!Self) {
    CONTEXT TmpContext;
    // If we are suspending a thread that isn't ourselves, try to suspend it first so we know internal JIT locks aren't being held.
    NtSuspendThread(*ThreadDup, NULL);
    // This will wait for the thread to be suspended
    TmpContext.ContextFlags = CONTEXT_CONTROL;
    NtGetContextThread(*ThreadDup, &TmpContext);
  }

  const auto [Err, CPUArea] = GetThreadCPUArea(*ThreadDup);
  if (Err) {
    return Err;
  }

  {
    std::scoped_lock Lock(ThreadCreationMutex);
    auto it = Threads.find(ThreadTID);
    if (it == Threads.end()) {
      // Thread already terminated
      return STATUS_SUCCESS;
    }

    Threads.erase(it);
    if (StatAllocHandler) {
      StatAllocHandler->DeallocateSlot(CPUArea.ThreadState()->ThreadStats);
    }
  }
  auto ThreadState = CPUArea.ThreadState();
  // Memory hooks run by the teardown below must not use the state it frees.
  CPUArea.ThreadState() = nullptr;

  delete GetFrontendThreadData(ThreadState);

  // GDT and LDT are mirrored, only free one.
  delete[] ThreadState->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT];

  const auto CallRetStackInfo = FEX::Windows::CallRetStack::GetInfoThread(ThreadState);
  CTX->DestroyThread(ThreadState);
  FEX::Windows::CallRetStack::Free(CallRetStackInfo);
  ::VirtualFree(reinterpret_cast<void*>(CPUArea.EmulatorStackLimit()), 0, MEM_RELEASE);
  if (ThreadTID == GetCurrentThreadId()) {
    FEX::Windows::DeinitCRTThread();
  }

  return STATUS_SUCCESS;
}

BOOLEAN BTCpu64IsProcessorFeaturePresent(UINT Feature) {
  return CPUFeatures->IsFeaturePresent(Feature) ? TRUE : FALSE;
}

void UpdateProcessorInformation(SYSTEM_CPU_INFORMATION* Info) {
  CPUFeatures->UpdateInformation(Info);
}
