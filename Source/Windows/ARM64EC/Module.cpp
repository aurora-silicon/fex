// SPDX-License-Identifier: MIT
/*
$info$
tags: Bin|ARM64EC
desc: Implements the ARM64EC BT module API using FEXCore
$end_info$
*/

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
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include "Windows/Common/Allocator.h"
#include "Windows/Common/Arm64ECFPCRState.h"
#include "Windows/Common/EnvironmentVariablesHandling.h"
#include "Windows/Common/FEXUnixLib.h"
#include "Windows/Common/SuspendAllThreads.h"
#include "Windows/Common/MemoryNotifyLock.h"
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

extern void* ExitFunctionEC;
extern void* ExitFunctionECDirect;
extern void* ExitFunctionECReturn;
extern void* CheckCall;
extern void* ExitFunctionSuspendPoint;
extern void* ExitFunctionSuspendResumePoint;
extern uint64_t SyscallTable[];
extern uint64_t SyscallTableEnd[];

static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp) == 0xb0, "Module.S RetToEntryThunk callret_sp offset mismatch");
static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_use) == 0xb8, "Module.S RetToEntryThunk callret_use offset mismatch");
static_assert(FEXCore::Core::CPUState::CALLRET_OUTSIDE == 4, "Module.S ExitFunctionEC CALLRET_OUTSIDE mismatch");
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
  FrontendThreadData(FEX::Windows::ScopedHandle&& ThreadHandle)
    : ThreadHandle {std::move(ThreadHandle)} {}
};

namespace {
fextl::unique_ptr<FEXCore::Context::Context> CTX;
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


void FillNtDllLUTs(HMODULE NtDll) {
  ULONG Size;
  const auto* LoadConfig =
    reinterpret_cast<_IMAGE_LOAD_CONFIG_DIRECTORY64*>(RtlImageDirectoryEntryToData(NtDll, true, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &Size));
  const auto* CHPEMetadata = reinterpret_cast<IMAGE_ARM64EC_METADATA*>(LoadConfig->CHPEMetadataPointer);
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

void HandleImageMap(uint64_t Address, bool MainImage = false) {
  fextl::string ModulePath = FEX::Windows::GetSectionFilePath(Address);
  fextl::string ModuleName = fextl::string {FEX::Windows::BaseName(ModulePath)};
  InvalidationTracker->HandleImageMap(ModuleName, Address);
  ImageTracker->HandleImageMap(ModulePath, Address, MainImage);
  if (!MainImage && (AsciiIEquals(ModuleName.c_str(), "kernelbase.dll") || AsciiIEquals(ModuleName.c_str(), "kernel32.dll"))) {
    RegisterKernelFastQPCAtImageMapLocked(static_cast<uintptr_t>(Address), ModuleName.c_str());
  }
}

void HandleImageUnmap(uint64_t Address, uint64_t Size) {
  ImageTracker->HandleImageUnmap(Address, Size);
}

struct FastLeafEntry {
  uint64_t NativeECAddr {};
  uint64_t FFSAddr {};
  uint32_t VerifiedBodySize {};
  FEXCore::HLE::Arm64ECFastLeafKind Kind {FEXCore::HLE::Arm64ECFastLeafKind::None};
  // FNV-1a of the 14-byte FFS followed by the first CodeHashLen bytes of the native body, taken at
  // registration. A revoked entry comes back only if its pages are execute-read again and this matches.
  uint64_t CodeHash {};
  uint32_t CodeHashLen {};
  // Set when a revoke covered the native body's page. The body may have changed, and x64 code other than
  // the FFS block may branch to it directly, so this revoke is kind-wide and never undone (as before).
  std::atomic<bool> NativeRevoked {false};
  std::atomic<bool> Active {false};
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
  return Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg || Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg;
}

uint64_t HashLeafCode(uintptr_t FFS, uintptr_t NativeEC, uint32_t NativeLen) {
  uint64_t Hash = 0xcbf29ce484222325ULL;
  const auto Mix = [&Hash](const uint8_t* Bytes, size_t Len) {
    for (size_t i = 0; i < Len; ++i) {
      Hash = (Hash ^ Bytes[i]) * 0x100000001b3ULL;
    }
  };
  Mix(reinterpret_cast<const uint8_t*>(FFS), FastLeafFFSLength);
  Mix(reinterpret_cast<const uint8_t*>(NativeEC), NativeLen);
  return Hash;
}

constexpr size_t MAX_ARM64EC_FAST_LEAVES = 128;
std::array<FastLeafEntry, MAX_ARM64EC_FAST_LEAVES> FastLeafEntries {};
std::atomic<size_t> FastLeafCount {0};
std::atomic<uint64_t> WineQpcArm64InfoPtr {0};
constexpr size_t MAX_FAST_QPC_TARGETS = 4;
std::array<std::atomic<uint64_t>, MAX_FAST_QPC_TARGETS> FastQPCNativeECAddrs {};
std::atomic<size_t> FastQPCNativeECAddrCount {0};
std::atomic<uint32_t> RevokedFastLeafMask {0};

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

bool IsPageExecuteRead(uintptr_t Addr, size_t* AvailRegionBytes = nullptr) {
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

bool IsPcInRegisteredDirectLeaf(uint64_t Pc, uint64_t TargetNativeECAddr) {
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  for (size_t i = 0; i < Count; ++i) {
    const auto& Entry = FastLeafEntries[i];
    if ((Entry.Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg || Entry.Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg) &&
        Entry.NativeECAddr == TargetNativeECAddr && Entry.VerifiedBodySize != 0 && Pc >= Entry.NativeECAddr &&
        Pc < Entry.NativeECAddr + Entry.VerifiedBodySize) {
      return true;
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
  const bool IsDirectLeaf =
    Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg || Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg;
  if (NativeEC >= (1ULL << 47) || !RtlIsEcCode(NativeEC)) {
    return false;
  }

  size_t FFSAvailBytes = 0;
  size_t NativeAvailBytes = 0;
  if (!IsPageExecuteRead(FFS, &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength ||
      !IsPageExecuteRead(NativeEC, &NativeAvailBytes) || NativeAvailBytes < sizeof(uint32_t)) {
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

  uint32_t VerifiedBodySize = 0;
  if (IsDirectLeaf) {
    if ((NativeEC & 3U) != 0) {
      return false;
    }
    const size_t MaxInsns = std::min<size_t>(64, NativeAvailBytes / sizeof(uint32_t));
    const size_t BodyBytes = FEXCore::VerifyArm64ECPureLeaf(reinterpret_cast<const uint32_t*>(NativeEC), MaxInsns);
    if (BodyBytes == 0) {
      LogMan::Msg::DFmt("FEX: Rejecting ARM64EC direct leaf {} (failed pure-leaf instruction verifier)", Name);
      return false;
    }
    VerifiedBodySize = static_cast<uint32_t>(BodyBytes);
  } else if (Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx) {
    const size_t BodyBytes = VerifyWineReleaseSRWExBody(NtDll, NativeEC, NativeAvailBytes);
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
  FastLeafEntries[Idx].NativeECAddr = NativeEC;
  FastLeafEntries[Idx].FFSAddr = FFS;
  FastLeafEntries[Idx].VerifiedBodySize = VerifiedBodySize;
  FastLeafEntries[Idx].Kind = Kind;
  FastLeafEntries[Idx].CodeHashLen = static_cast<uint32_t>(std::min<size_t>(VerifiedBodySize ? VerifiedBodySize : 32, NativeAvailBytes));
  FastLeafEntries[Idx].CodeHash = HashLeafCode(FFS, NativeEC, FastLeafEntries[Idx].CodeHashLen);
  FastLeafEntries[Idx].NativeRevoked.store(false, std::memory_order_relaxed);
  FastLeafEntries[Idx].Active.store(true, std::memory_order_release);
  FastLeafCount.store(Idx + 1, std::memory_order_release);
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
  const bool IsDirectLeaf =
    Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg || Kind == FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg;
  const auto FailRegistration = [&]() {
    if (!IsDirectLeaf) {
      RevokedFastLeafMask.fetch_or(1U << FEXCore::ToUnderlying(Kind), std::memory_order_release);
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
    RevokedFastLeafMask.fetch_or(1U << FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC),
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

  static constexpr const char* Direct0ArgExports[] = {
    "NtGetTickCount",
    "NtCurrentTeb",
    "RtlGetCurrentPeb",
    "RtlGetLastWin32Error",
    "RtlSetLastWin32Error",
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

  LogMan::Msg::IFmt("FEX: Registered {} ARM64EC fast-leaf ntdll exports (qpc_info={})", FastLeafCount.load(std::memory_order_relaxed),
                    WineQpcArm64InfoPtr.load(std::memory_order_relaxed) != 0);
}

FEXCore::HLE::Arm64ECFastLeafKind LookupArm64ECFastLeaf(uint64_t NativeECAddress) {
  const uint32_t Revoked = RevokedFastLeafMask.load(std::memory_order_acquire);
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  for (size_t i = 0; i < Count; ++i) {
    const auto& Entry = FastLeafEntries[i];
    if (Entry.NativeECAddr == NativeECAddress && Entry.Active.load(std::memory_order_acquire)) {
      if (Revoked & (1U << FEXCore::ToUnderlying(Entry.Kind))) {
        return FEXCore::HLE::Arm64ECFastLeafKind::None;
      }
      return Entry.Kind;
    }
  }
  return FEXCore::HLE::Arm64ECFastLeafKind::None;
}

// kernel32/kernelbase exports that are pure integer leaves in Wine's ARM64EC build (TEB/PEB reads,
// no FP, no SP, no calls). x64 games call them through the module's .hexpthk fast-forward
// sequences; without a fast leaf every call pays the full ExitFunctionEC transition (FPCR msr,
// dispatcher re-entry) for a 2-6 instruction body. SCP:SL's main thread makes ~70 % of its
// x64->native transitions to TlsGetValue and GetCurrentThreadId. Each body still has to pass
// VerifyArm64ECPureLeaf at registration, so a different implementation is simply not registered.
// The argument, if any, is an integer (never dereferenced as a pointer), hence Direct0Arg.
constexpr const char* KernelDirect0ArgLeafExports[] = {
  "TlsGetValue", "TlsSetValue", "GetCurrentThreadId", "GetCurrentProcessId", "GetLastError", "SetLastError",
  "GetCurrentThread", "GetCurrentProcess", "GetProcessHeap", "GetTickCount", "GetTickCount64",
  "FlsGetValue", "GetCurrentProcessorNumber",
};

// Pure leaves taking one pointer argument in x0 (protected by DirectCallECLeaf1Arg page-straddle guard).
constexpr const char* KernelDirect1ArgLeafExports[] = {
  "QueryPerformanceFrequency", "GetSystemTimeAsFileTime", "GetCurrentProcessorNumberEx",
  "QueryUnbiasedInterruptTime", "QueryInterruptTime",
};

struct KernelLeafModule {
  std::atomic<uint64_t> Base {};
  std::atomic<uint64_t> End {};
  std::atomic<bool> Done {};
};
std::array<KernelLeafModule, 2> KernelLeafModules {};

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
  if (!Exports) {
    return 0;
  }
  const auto ExportDirRVA = reinterpret_cast<uintptr_t>(Exports) - Base;
  const auto* NameTable = reinterpret_cast<const uint32_t*>(Base + Exports->AddressOfNames);
  const auto* FunctionTable = reinterpret_cast<const uint32_t*>(Base + Exports->AddressOfFunctions);
  const auto* OrdinalTable = reinterpret_cast<const uint16_t*>(Base + Exports->AddressOfNameOrdinals);
  for (DWORD Idx = 0; Idx < Exports->NumberOfNames; ++Idx) {
    if (strcmp(reinterpret_cast<const char*>(Base + NameTable[Idx]), Name) != 0) {
      continue;
    }
    if (OrdinalTable[Idx] >= Exports->NumberOfFunctions) {
      return 0;
    }
    const uintptr_t RVA = FunctionTable[OrdinalTable[Idx]];
    *IsForwarder = RVA >= ExportDirRVA && RVA < ExportDirRVA + Size;
    return RVA;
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
  const uint32_t FastQPCBit = 1U << FEXCore::ToUnderlying(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC);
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

  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  for (size_t i = 0; i < Count; ++i) {
    if (FastLeafEntries[i].FFSAddr == FFS && FastLeafEntries[i].NativeECAddr == NativeEC) {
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
  const bool AllDone = KernelLeafModules[0].Done.load(std::memory_order_acquire) && KernelLeafModules[1].Done.load(std::memory_order_acquire);
  if (AllDone) {
    return KernelLeafRegistration::NotKernel;
  }
  for (const auto& Module : KernelLeafModules) {
    const auto Base = Module.Base.load(std::memory_order_acquire);
    if (Base && NativeECAddress >= Base && NativeECAddress < Module.End.load(std::memory_order_acquire) &&
        Module.Done.load(std::memory_order_acquire)) {
      return KernelLeafRegistration::AlreadyDone;
    }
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
  if (AsciiIEquals(ModuleName, "kernelbase.dll")) {
    Slot = 0;
  } else if (AsciiIEquals(ModuleName, "kernel32.dll")) {
    Slot = 1;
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
  Module.Done.store(true, std::memory_order_release);
  LogMan::Msg::IFmt("FEX: Registered {} ARM64EC direct leaves in {}", Registered, ModuleName);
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
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  FastLeafEntry* Matched = nullptr;
  for (size_t i = 0; i < Count; ++i) {
    auto& Entry = FastLeafEntries[i];
    if (Entry.NativeECAddr != NativeECAddress) {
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

  if (IsDirectLeafKind(Matched->Kind)) {
    const uint32_t KindBit = 1U << FEXCore::ToUnderlying(Matched->Kind);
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
  bool HasInactive = false;
  for (size_t i = 0; i < Count; ++i) {
    const auto& Other = FastLeafEntries[i];
    if (Other.Kind != Matched->Kind) {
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
      if (Other.Kind == Matched->Kind && !Other.Active.load(std::memory_order_acquire)) {
        if (!ReviveFastLeafEntryLocked(Other, false)) {
          break;
        }
      }
    }
  }
  const auto Revived = LookupArm64ECFastLeaf(NativeECAddress);
  return Revived == FEXCore::HLE::Arm64ECFastLeafKind::None ? FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable : Revived;
}

void ApplyFastLeafPointersToFrame(FEXCore::Core::CpuStateFrame* Frame) {
  if (!Frame || !SignalDelegator) {
    return;
  }
  const auto& Addrs = SignalDelegator->GetConfig().Arm64ECFastLeaves;
  const uint32_t Revoked = RevokedFastLeafMask.load(std::memory_order_acquire);
  const auto IsRevoked = [&](FEXCore::HLE::Arm64ECFastLeafKind Kind) {
    return (Revoked & (1U << FEXCore::ToUnderlying(Kind))) != 0;
  };

  Frame->Pointers.WineQpcArm64Info =
    IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::FastQPC) ? 0 : WineQpcArm64InfoPtr.load(std::memory_order_acquire);
  if (Addrs.LeafFallbackEC) {
    Frame->Pointers.DirectCallECLeaf0Arg =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg) ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeaf0Arg;
    Frame->Pointers.DirectCallECLeaf1Arg =
      IsRevoked(FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg) ? Addrs.LeafFallbackEC : Addrs.DirectCallECLeaf1Arg;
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
  }
}

void RevokeArm64ECFastLeavesInRangeLocked(uint64_t Address, uint64_t Size) {
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  if (Count == 0 || Size == 0) {
    return;
  }

  const PageInterval Range = PageIntervalFor(Address, Size);
  bool AnyRevoked = false;

  for (size_t i = 0; i < Count; ++i) {
    auto& Entry = FastLeafEntries[i];
    const PageInterval NativeRange = PageIntervalFor(Entry.NativeECAddr, Entry.CodeHashLen);
    const PageInterval FFSRange = PageIntervalFor(Entry.FFSAddr, FastLeafFFSLength);
    const bool NativeHit = IntervalsOverlap(NativeRange, Range);
    const bool FFSHit = IntervalsOverlap(FFSRange, Range);
    if (!NativeHit && !FFSHit) {
      continue;
    }

    const bool WasActive = Entry.Active.load(std::memory_order_acquire);
    const bool NewNativeRevoke = NativeHit && !Entry.NativeRevoked.load(std::memory_order_acquire);
    if (!WasActive && !NewNativeRevoke) {
      continue;
    }

    if (WasActive) {
      Entry.Active.store(false, std::memory_order_release);
    }
    // A change that only touches the FFS page (SCP:SL flips two ntdll .hexpthk pages to writable and back
    // without changing a byte) cannot change what the fast path does: the leaf never runs the FFS, and an
    // FFS rewrite is caught by the normal x64 code invalidation. So a Direct leaf is revoked on its own
    // and may be revived (ReviveFastLeafEntryLocked); a stub kind keeps its kind mask, which it is the
    // only entry of. A change to the native body's page stays kind-wide and permanent, even if the entry
    // was already inactive from an overlapping FFS revoke.
    if (NewNativeRevoke) {
      Entry.NativeRevoked.store(true, std::memory_order_release);
    }
    if (NewNativeRevoke || (WasActive && !IsDirectLeafKind(Entry.Kind))) {
      RevokedFastLeafMask.fetch_or(1U << FEXCore::ToUnderlying(Entry.Kind), std::memory_order_release);
      AnyRevoked = true;
    }
    if (InvalidationTracker) {
      InvalidationTracker->InvalidateAlignedInterval(FFSRange.Start, FFSRange.End - FFSRange.Start, false);
      InvalidationTracker->InvalidateAlignedInterval(NativeRange.Start, NativeRange.End - NativeRange.Start, false);
    }
  }

  if (AnyRevoked) {
    for (auto& [TID, Thread] : Threads) {
      ApplyFastLeafPointersToFrame(Thread->CurrentFrame);
    }
  }
}

// The counterpart of RevokeArm64ECFastLeavesInRangeLocked: once the pages of a revoked entry are
// execute-read again and its FFS and native body hash to the registration value, the code is the code
// that was verified, so the entry goes back in. Its FFS page is invalidated so the block that was
// compiled with the slow ExitFunctionEC path in the meantime is recompiled with the fast leaf.
// Caller holds ThreadCreationMutex (no protection change can be in flight).
bool ReviveFastLeafEntryLocked(FastLeafEntry& Entry, bool Invalidate) {
  if (Entry.Active.load(std::memory_order_acquire) || !Entry.CodeHashLen || Entry.NativeRevoked.load(std::memory_order_acquire)) {
    return false;
  }
  const uint32_t KindBit = 1U << FEXCore::ToUnderlying(Entry.Kind);
  if (IsDirectLeafKind(Entry.Kind) && (RevokedFastLeafMask.load(std::memory_order_acquire) & KindBit) != 0) {
    return false;
  }
  const size_t Count = FastLeafCount.load(std::memory_order_acquire);
  if (!IsDirectLeafKind(Entry.Kind)) {
    for (size_t i = 0; i < Count; ++i) {
      const auto& Other = FastLeafEntries[i];
      if (Other.Kind == Entry.Kind && Other.NativeRevoked.load(std::memory_order_acquire)) {
        return false;
      }
    }
  }
  size_t FFSAvailBytes = 0;
  size_t NativeAvailBytes = 0;
  if (!IsPageExecuteRead(Entry.FFSAddr, &FFSAvailBytes) || FFSAvailBytes < FastLeafFFSLength ||
      !IsPageExecuteRead(Entry.NativeECAddr, &NativeAvailBytes) || NativeAvailBytes < Entry.CodeHashLen ||
      HashLeafCode(Entry.FFSAddr, Entry.NativeECAddr, Entry.CodeHashLen) != Entry.CodeHash) {
    return false;
  }
  Entry.Active.store(true, std::memory_order_release);
  bool KindRestored = IsDirectLeafKind(Entry.Kind);
  if (!IsDirectLeafKind(Entry.Kind)) {
    bool AllActive = true;
    for (size_t i = 0; i < Count; ++i) {
      const auto& Other = FastLeafEntries[i];
      if (Other.Kind == Entry.Kind && !Other.Active.load(std::memory_order_acquire)) {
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
    if (IsDirectLeafKind(Entry.Kind)) {
      const PageInterval FFSRange = PageIntervalFor(Entry.FFSAddr, FastLeafFFSLength);
      InvalidationTracker->InvalidateAlignedInterval(FFSRange.Start, FFSRange.End - FFSRange.Start, false);
    } else {
      for (size_t i = 0; i < Count; ++i) {
        const auto& Other = FastLeafEntries[i];
        if (Other.Kind == Entry.Kind) {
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
  if (Count == 0 || Size == 0) {
    return;
  }
  const PageInterval Range = PageIntervalFor(Address, Size);
  uint32_t TouchedStubKindMask = 0;
  for (size_t i = 0; i < Count; ++i) {
    auto& Entry = FastLeafEntries[i];
    const PageInterval NativeRange = PageIntervalFor(Entry.NativeECAddr, Entry.CodeHashLen);
    const PageInterval FFSRange = PageIntervalFor(Entry.FFSAddr, FastLeafFFSLength);
    if (IntervalsOverlap(NativeRange, Range) || IntervalsOverlap(FFSRange, Range)) {
      ReviveFastLeafEntryLocked(Entry, true);
      if (!IsDirectLeafKind(Entry.Kind)) {
        TouchedStubKindMask |= 1U << FEXCore::ToUnderlying(Entry.Kind);
      }
    }
  }
  const uint32_t StillMasked = TouchedStubKindMask & RevokedFastLeafMask.load(std::memory_order_acquire);
  if (StillMasked != 0) {
    for (size_t i = 0; i < Count; ++i) {
      auto& Entry = FastLeafEntries[i];
      if (!IsDirectLeafKind(Entry.Kind) && (StillMasked & (1U << FEXCore::ToUnderlying(Entry.Kind))) != 0 &&
          !Entry.Active.load(std::memory_order_acquire)) {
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
    State.es_idx = Context.SegEs & 0xffff;
    State.cs_idx = Context.SegCs & 0xffff;
    State.ss_idx = Context.SegSs & 0xffff;
    State.ds_idx = Context.SegDs & 0xffff;
    State.fs_idx = Context.SegFs & 0xffff;
    State.gs_idx = Context.SegGs & 0xffff;

    // The TEB is the only populated GDT entry by default
    const auto TEB = reinterpret_cast<uint64_t>(NtCurrentTeb());
    auto GDT = State.GetSegmentFromIndex(State, (Context.SegGs & 0xffff));
    State.SetGDTBase(GDT, TEB);
    State.SetGDTLimit(GDT, 0xF'FFFFU);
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

static void ReconstructThreadState(FEXCore::Core::InternalThreadState* Thread, ARM64_NT_CONTEXT& Context) {
  const auto& Config = SignalDelegator->GetConfig();
  auto& State = Thread->CurrentFrame->State;

  State.rip = CTX->RestoreRIPFromHostPC(Thread, Context.Pc);
  Context.Fpcr = CTX->RestoreFPCRFromHostPC(Thread, Context.Pc, Context.Fpcr);

  // Spill all SRA GPRs
  for (size_t i = 0; i < Config.SRAGPRCount; i++) {
    State.gregs[i] = Context.X[Config.SRAGPRMapping[i]];
  }

  // Spill all SRA FPRs
  for (size_t i = 0; i < Config.SRAFPRCount; i++) {
    memcpy(State.xmm.sse.data[i], &Context.V[Config.SRAFPRMapping[i]], sizeof(__uint128_t));
  }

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
static ARM64_NT_CONTEXT StoreStateToPackedECContext(FEXCore::Core::InternalThreadState* Thread, uint32_t FPCR, uint32_t FPSR) {
  ARM64_NT_CONTEXT ECContext {};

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

  CTX->ReconstructXMMRegisters(Thread, reinterpret_cast<__uint128_t*>(&ECContext.V[0]), reinterpret_cast<__uint128_t*>(&ECContext.V[16]));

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

  return ECContext;
}

static void RaiseException(FEXCore::Core::InternalThreadState* Thread, const EXCEPTION_RECORD& Rec, ARM64_NT_CONTEXT& GuestContext) {
  auto& Fault = Thread->CurrentFrame->SynchronousFaultData;

  // X64 Windows always clears TF, DF and AF when handling an exception, restoring after.
  // Current ARM64EC windows can only restore NZCV+SS when returning from an exception and other flags are left untouched from the handler context.
  // TODO: Can extend wine to support this by mapping the remaining EFlags into reserved cpsr members.
  uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
  EFlags &= ~(1 << FEXCore::X86State::RFLAG_TF_RAW_LOC);
  CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);

  BOOL FirstChance = TRUE;
  EXCEPTION_RECORD GuestRec = FEX::Windows::HandleGuestException(Fault, Rec, GuestContext.Pc, GuestContext.X8, GuestContext.X0, FirstChance);
  if (GuestRec.ExceptionCode == EXCEPTION_SINGLE_STEP) {
    GuestContext.Cpsr &= ~(1 << 21); // PSTATE.SS
  } else if (GuestRec.ExceptionCode == EXCEPTION_BREAKPOINT) {
    // INT3 will set RIP to the instruction following it, undo this (any edge cases with multibyte instructions that trigger breakpoints are bugs present in Windows also)
    GuestContext.Pc -= 1;
  }

  NtRaiseExceptionNative(&GuestRec, &GuestContext, FirstChance);
}

static void RethrowGuestException(FEXCore::Core::InternalThreadState* Thread, const EXCEPTION_RECORD& Rec, ARM64_NT_CONTEXT& HostContext) {
  LogMan::Msg::DFmt("Reconstructing context");
  if (!IsDispatcherAddress(HostContext.Pc)) {
    ReconstructThreadState(Thread, HostContext);
  }
  auto GuestContext = StoreStateToPackedECContext(Thread, HostContext.Fpcr, HostContext.Fpsr);
  LogMan::Msg::DFmt("pc: {:X} rip: {:X}", HostContext.Pc, GuestContext.Pc);

  RaiseException(Thread, Rec, GuestContext);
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

  auto Context = StoreStateToPackedECContext(Thread, static_cast<uint32_t>(FPCR), static_cast<uint32_t>(FPSR));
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

  RaiseException(Thread, Record, Context);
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
    KiUserExceptionDispatcherStackLayout DispatchArgs {
      .Context = StoreStateToPackedECContext(Thread, static_cast<uint32_t>(FPCR), static_cast<uint32_t>(FPSR)),
      .Rec = {.ExceptionCode = STATUS_EMULATION_SYSCALL}};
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
    InvalidationTracker->InvalidateAlignedInterval(Start, Length, false);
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

  void PreCompile() override {
    ProcessPendingCrossProcessEmulatorWork();
  }

  FEXCore::HLE::Arm64ECFastLeafKind ClassifyArm64ECFastLeaf(uint64_t NativeECAddress) const override {
    return ::ClassifyArm64ECFastLeaf(NativeECAddress);
  }

  uint64_t ResolveArm64ECEntryThunk(uint64_t BlockEntry, uint64_t NativeECAddress) const override {
    if ((NativeECAddress & 3ULL) != 0 || NativeECAddress < 4 || NativeECAddress >= (1ULL << 47) || !RtlIsEcCode(NativeECAddress)) {
      return 0;
    }

    // Require NativeECAddress - 4 and NativeECAddress to lie in a committed PAGE_EXECUTE_READ
    // MEM_IMAGE region (exact equality rejects PAGE_GUARD and writable/JIT pages).
    MEMORY_BASIC_INFORMATION TargetInfo {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(NativeECAddress - 4), &TargetInfo, sizeof(TargetInfo)) ||
        TargetInfo.State != MEM_COMMIT || TargetInfo.Type != MEM_IMAGE || TargetInfo.Protect != PAGE_EXECUTE_READ ||
        !TargetInfo.AllocationBase) {
      return 0;
    }
    const uintptr_t TargetRegionEnd = reinterpret_cast<uintptr_t>(TargetInfo.BaseAddress) + TargetInfo.RegionSize;
    if (NativeECAddress > TargetRegionEnd || (TargetRegionEnd - (NativeECAddress - 4)) < 4) {
      return 0;
    }

    // Require BlockEntry (e.g. intra-DLL .hexpthk FFS stub) to share AllocationBase so image
    // unload invalidates the JIT block simultaneously with the native target and entry thunk.
    MEMORY_BASIC_INFORMATION BlockInfo {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(BlockEntry), &BlockInfo, sizeof(BlockInfo)) || BlockInfo.State != MEM_COMMIT ||
        BlockInfo.Type != MEM_IMAGE || BlockInfo.AllocationBase != TargetInfo.AllocationBase) {
      return 0;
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

    MEMORY_BASIC_INFORMATION ThunkInfo {};
    if (!::VirtualQuery(reinterpret_cast<LPCVOID>(EntryThunk), &ThunkInfo, sizeof(ThunkInfo)) || ThunkInfo.State != MEM_COMMIT ||
        ThunkInfo.Type != MEM_IMAGE || ThunkInfo.Protect != PAGE_EXECUTE_READ || ThunkInfo.AllocationBase != TargetInfo.AllocationBase) {
      return 0;
    }

    return EntryThunk;
  }
};
} // namespace Exception

extern "C" void SyncThreadContext(CONTEXT* Context) {
  ProcessPendingCrossProcessEmulatorWork();
  auto* Thread = GetCPUArea().ThreadState();
  Thread->CurrentFrame->AFPActive = 0;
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
    FEXCore::DiskCache::SetFileMapper(FEX::Windows::UnixLib::MapFile, FEX::Windows::UnixLib::UnmapFile);
  }

  bool SupportsAPFLG = false;
  bool AllowFastRetToEntry = false;
  {
    auto HostFeatures = FEX::Windows::CPUFeatures::FetchHostFeatures(IsWine, FEXCore::HostFeatures::HostTypeEnum::Arm64ec,
                                                                     FEX::Windows::UnixLib::GetPID(), ProbeWineAPFLGCPSR);
    SupportsAPFLG = HostFeatures.SupportsAPFLG;
    AllowFastRetToEntry = !HostFeatures.SupportsSVE() && (!HostFeatures.SupportsAFP || HostFeatures.ProcessFeatures.LazyAFP);
    FEX_CONFIG_OPT(TSOEnabled, TSOENABLED);
    if (TSOEnabled() && FEX::Windows::UnixLib::TryEnableHardwareTSO()) {
      HostFeatures.SupportsHardwareTSO = true;
    }
    LogMan::Msg::IFmt("FEX: ARM64EC features: UnixLib={} HardwareTSO={} APFLG={} AFP={} LazyAFP={} RPRES={} FlagM2={} ECV={} FastRetToEntry={}",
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

  if (CTX->IsAddressInGivenBackCodeBuffer(Thread, NativeContext->Pc)) {
    ERROR_AND_DIE_FMT("Thread {:X} is in a code buffer that was given back: pc: {:X}", GetCurrentThreadId(), NativeContext->Pc);
  }

  if (Exception->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
    const auto FaultAddress = static_cast<uint64_t>(Exception->ExceptionInformation[1]);

    if (FEX::Windows::CallRetStack::HandleAccessViolation(Thread, FaultAddress, NativeContext->X17)) {
      return true;
    }

    if (FEX::Windows::JITGuardPage::HandleJITGuardPage(Thread, reinterpret_cast<void*>(FaultAddress), NativeContext->X,
                                                       reinterpret_cast<__uint128_t*>(NativeContext->V), &NativeContext->Pc)) {
      return true;
    }

    if (FEXCore::TryReplayArm64ECFastLeafFault(SignalDelegator->GetConfig().Arm64ECFastLeaves, NativeContext->Pc, NativeContext->Lr,
                                               NativeContext->X0, NativeContext->X9, NativeContext->X17, NativeContext->X13, NativeContext->X14,
                                               Thread->CurrentFrame->State.callret_sp, CPUArea.Area->InSimulation != 0,
                                               IsPcInRegisteredDirectLeaf)) {
      return true;
    }

    if (FastQPCNativeECAddrCount.load(std::memory_order_acquire) != 0 && CPUArea.Area->InSimulation != 0 &&
        CTX->IsAddressInCodeBuffer(Thread, NativeContext->Pc)) {
      const uint64_t RestoredRIP = CTX->RestoreRIPFromHostPC(Thread, NativeContext->Pc);
      if (const uint64_t QpcNativeAddr = MatchFastQPCNativeECAddr(RestoredRIP);
          QpcNativeAddr != 0 &&
          FEXCore::TryReplayArm64ECInlineQPCFault(SignalDelegator->GetConfig().Arm64ECFastLeaves, NativeContext->Pc, NativeContext->X9,
                                                  RestoredRIP, QpcNativeAddr, true, true)) {
        return true;
      }
    }

    std::scoped_lock Lock(ThreadCreationMutex);
    if (InvalidationTracker && InvalidationTracker->HandleRWXAccessViolation(Thread, NativeContext->Pc, FaultAddress)) {
      FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSMCCount, 1);
      if (CTX->IsAddressInCodeBuffer(Thread, NativeContext->Pc) && !CTX->IsCurrentBlockSingleInst(CPUArea.ThreadState(), NativeContext->Pc) &&
          CTX->IsAddressInCurrentBlock(Thread, NativeContext->Pc, FaultAddress & FEXCore::Utils::FEX_PAGE_MASK, FEXCore::Utils::FEX_PAGE_SIZE)) {
        // If we are not patching ourself (single inst block case) and potentially patching the current block, this is inline SMC. Reconstruct the current context (before the SMC write) then single step the write to reduce it to regular SMC.
        Exception::ReconstructThreadState(Thread, *NativeContext);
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

  bool IsJIT = CTX->IsAddressInCodeBuffer(Thread, NativeContext->Pc);
  if (Exception->ExceptionCode == EXCEPTION_DATATYPE_MISALIGNMENT && Exception::HandleUnalignedAccess(CPUArea, *NativeContext, IsJIT)) {
    LogMan::Msg::DFmt("Handled unaligned atomic: new pc: {:X}", NativeContext->Pc);
    return true;
  }

  if (NativeContext->Pc == reinterpret_cast<uint64_t>(&FEXCore::Assert::ForcedAssert)) {
    LogMan::Msg::DFmt("FEX: Forced assert");
    NtTerminateProcess(NtCurrentProcess(), 0x42);
  }

  if (!FEX::Windows::ARM64EC::ShouldClearLazyAFPOnExceptionExit(IsJIT, IsDispatcherAddress(NativeContext->Pc))) {
    LogMan::Msg::DFmt("Passing through exception");
    return false;
  }

  // The JIT (in CompileBlock) emits code to check the suspend doorbell at the start of every block, and run the following instruction if it is set:
  static constexpr uint32_t SuspendTrapMagic {0xD4395FC0}; // brk #0xCAFE
  if (Exception->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION && *reinterpret_cast<uint32_t*>(NativeContext->Pc) == SuspendTrapMagic) {
    Exception::ReconstructThreadState(Thread, *NativeContext);
    *NativeContext = Exception::StoreStateToPackedECContext(Thread, NativeContext->Fpcr, NativeContext->Fpsr);
    LogMan::Msg::DFmt("Suspending: RIP: {:X} SP: {:X}", NativeContext->Pc, NativeContext->Sp);
    CPUArea.Area->InSimulation = 0;
    *CPUArea.Area->SuspendDoorbell = 0;
    return true;
  }

  if (IsEmulatorStackAddress(CPUArea, reinterpret_cast<uint64_t>(__builtin_frame_address(0)))) {
    Exception::RethrowGuestException(Thread, *Exception, *NativeContext);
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
    MemoryNotify.EndFree(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), !Status);
  }
}

void NotifyMemoryProtect(void* Address, SIZE_T Size, ULONG NewProt, BOOL After, NTSTATUS Status) {
  auto* ThreadState = GetCPUArea().ThreadState();
  if (!InvalidationTracker || !ThreadState) {
    return;
  }

  auto& Mode = GetFrontendThreadData(ThreadState)->ProtectNotifyMode;
  if (!After) {
    Mode = MemoryNotify.BeginProtect(*InvalidationTracker, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), NewProt);
  } else {
    MemoryNotify.EndProtect(*InvalidationTracker, Mode, reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size), NewProt, !Status,
                            [&] {
                              if (NewProt == PAGE_EXECUTE_READ) {
                                ReviveArm64ECFastLeavesInRangeLocked(reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size));
                              } else {
                                RevokeArm64ECFastLeavesInRangeLocked(reinterpret_cast<uint64_t>(Address), static_cast<uint64_t>(Size));
                              }
                            });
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
  }
}

void FlushInstructionCacheHeavy(const void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  InvalidationTracker->InvalidateAlignedInterval(Addr, Len, false);
}

void BTCpu64FlushInstructionCache(const void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  InvalidationTracker->InvalidateAlignedInterval(Addr, Len, false);
}

void BTCpu64NotifyMemoryDirty(void* Address, SIZE_T Size) {
  if (!InvalidationTracker || !GetCPUArea().ThreadState()) {
    return;
  }
  const auto Addr = reinterpret_cast<uint64_t>(Address);
  const auto Len = static_cast<uint64_t>(Size);
  if (Addr && Len && !InvalidationTracker->IntersectsExecutable(Addr, Len)) {
    return;
  }

  std::scoped_lock Lock(ThreadCreationMutex);
  RevokeArm64ECFastLeavesInRangeLocked(Addr, Len);
  InvalidationTracker->InvalidateAlignedInterval(Addr, Len, false);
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
    // Apply fast-leaf pointers under ThreadCreationMutex alongside Threads.emplace so a
    // concurrent revoke can never miss this thread or leave it with stale fast pointers.
    ApplyFastLeafPointersToFrame(Thread->CurrentFrame);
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
