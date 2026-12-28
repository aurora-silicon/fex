// SPDX-License-Identifier: MIT
#define NTDDI_VERSION 0x0A000005
#define WINAPI
#define WINBASEAPI

#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cerrno>
#include <ntstatus.h>
#include <winternl.h>
#include <windows.h>
#include <processenv.h>
#include <atomic>
#include <iterator>
#include <type_traits>
#include <FEXCore/Utils/WinSyncAndSHMHelpers.h>
#include "../Priv.h"
#include "SyncCore.h"

// FEX runs on the guest's own threads, so it must not block on anything that parks the thread with
// NtWaitForAlertByThreadId: Wine's (and Windows') RtlWaitOnAddress, and the SRW locks, condition variables and
// critical sections built on it. That alert is a single per-thread flag shared with the guest. The guest's
// RtlWaitOnAddress queues itself and then makes its NtWaitForAlertByThreadId syscall; if FEX blocks on one of those
// locks in between (compiling or linking a block under a contended CodeInvalidationMutex, say), FEX's wait consumes
// the guest's wakeup, and the guest thread sleeps forever on a lock that is free. So everything FEX blocks on here
// parks on an NT event of its own and never touches the thread alert.
namespace {
struct WinSyncOps {
  using HandleType = HANDLE;
  static constexpr HandleType NullHandle = nullptr;

  static HandleType CreateAutoResetEvent() {
    HANDLE Event {};
    if (NtCreateEvent(&Event, EVENT_ALL_ACCESS, nullptr, SynchronizationEvent, FALSE)) {
      // No event means no way to park; fail loudly rather than spin or lose wakeups.
      __fastfail(0);
    }
    return Event;
  }

  static void CloseEvent(HandleType Event) {
    NtClose(Event);
  }

  static void SignalEvent(HandleType Event) {
    NtSetEvent(Event, nullptr);
  }

  static bool WaitEvent(HandleType Event, bool HasTimeout, int64_t RelativeTimeout100ns) {
    LARGE_INTEGER Time;
    LARGE_INTEGER* TimeoutPtr = nullptr;
    if (HasTimeout) {
      Time.QuadPart = RelativeTimeout100ns;
      TimeoutPtr = &Time;
    }
    return NtWaitForSingleObject(Event, FALSE, TimeoutPtr) == STATUS_WAIT_0;
  }

  static void YieldCPU() {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
    // Match FEXCore::Utils::SpinWaitLock: `yield` is a 1-cycle NOP on Apple Silicon,
    // whereas `isb` pauses the spin pipeline without hammering the shared cache line.
    __asm__ __volatile__("isb" ::: "memory");
#else
    YieldProcessor();
#endif
  }

  static uintptr_t CurrentThreadId() {
    return reinterpret_cast<uintptr_t>(GetCurrentTEB()->ClientId.UniqueThread);
  }
};

// Constant-initialized in .bss with a trivial destructor so sync primitives remain usable
// through process startup and DLL teardown without dynamic init or atexit ordering issues.
constinit FEX::Windows::SyncCore::SyncEngine<WinSyncOps> GlobalEngine;
static_assert(std::is_trivially_destructible_v<decltype(GlobalEngine)>);

FEX::Windows::SyncCore::SyncEngine<WinSyncOps>& Engine() {
  return GlobalEngine;
}

std::atomic<uint32_t>& Word(void* Ptr) {
  return *reinterpret_cast<std::atomic<uint32_t>*>(Ptr);
}

// Critical section, on the CRITICAL_SECTION's own fields: LockCount is 0 free, 1 held, 2 held with waiters.
// ntdll's convention is -1 free, so an object set up by RtlInitializeCriticalSection or a static -1 initializer
// deadlocks here. Only InitializeCriticalSection below may initialize objects these shims enter; nothing in FEX
// does otherwise.
std::atomic<uint32_t>& CSWord(LPCRITICAL_SECTION CS) {
  return *reinterpret_cast<std::atomic<uint32_t>*>(&CS->LockCount);
}

std::atomic<uintptr_t>& CSOwner(LPCRITICAL_SECTION CS) {
  return *reinterpret_cast<std::atomic<uintptr_t>*>(&CS->OwningThread);
}

uint32_t& CSRecursion(LPCRITICAL_SECTION CS) {
  return *reinterpret_cast<uint32_t*>(&CS->RecursionCount);
}
} // namespace

WINBOOL WaitOnAddress(volatile void* Address, void* CompareAddress, SIZE_T AddressSize, DWORD dwMilliseconds) {
  if (!FEXCore::Utils::WinSyncSHM::IsValidWinWaitAddressSize(AddressSize)) {
    SetLastError(ERROR_INVALID_PARAMETER);
    return FALSE;
  }
  const bool HasTimeout = dwMilliseconds != INFINITE;
  const int64_t RelativeTimeout100ns = HasTimeout ? static_cast<int64_t>(dwMilliseconds) * -10000 : 0;
  if (Engine().ParkOnAddress(Address, CompareAddress, AddressSize, HasTimeout, RelativeTimeout100ns)) {
    return TRUE;
  }
  SetLastError(ERROR_TIMEOUT);
  return FALSE;
}

void WakeByAddressAll(PVOID Address) {
  Engine().UnparkAddress(Address, true);
}

void WINAPI WakeByAddressSingle(PVOID Address) {
  Engine().UnparkAddress(Address, false);
}

DLLEXPORT_FUNC(void, InitializeSRWLock, (PSRWLOCK SRWLock)) {
  SRWLock->Ptr = nullptr;
}

void AcquireSRWLockExclusive(PSRWLOCK SRWLock) {
  Engine().AcquireSRWLockExclusive(Word(SRWLock));
}

void ReleaseSRWLockExclusive(PSRWLOCK SRWLock) {
  Engine().ReleaseSRWLockExclusive(Word(SRWLock));
}

void AcquireSRWLockShared(PSRWLOCK SRWLock) {
  Engine().AcquireSRWLockShared(Word(SRWLock));
}

void ReleaseSRWLockShared(PSRWLOCK SRWLock) {
  Engine().ReleaseSRWLockShared(Word(SRWLock));
}

DLLEXPORT_FUNC(BOOLEAN, TryAcquireSRWLockShared, (PSRWLOCK SRWLock)) {
  return Engine().TryAcquireSRWLockShared(Word(SRWLock));
}

DLLEXPORT_FUNC(BOOLEAN, TryAcquireSRWLockExclusive, (PSRWLOCK SRWLock)) {
  return Engine().TryAcquireSRWLockExclusive(Word(SRWLock));
}

DLLEXPORT_FUNC(void, InitializeCriticalSection, (LPCRITICAL_SECTION lpCriticalSection)) {
  *lpCriticalSection = {};
}

DLLEXPORT_FUNC(void, EnterCriticalSection, (LPCRITICAL_SECTION lpCriticalSection)) {
  Engine().EnterCriticalSection(CSWord(lpCriticalSection), CSOwner(lpCriticalSection), CSRecursion(lpCriticalSection));
}

DLLEXPORT_FUNC(void, LeaveCriticalSection, (LPCRITICAL_SECTION lpCriticalSection)) {
  Engine().LeaveCriticalSection(CSWord(lpCriticalSection), CSOwner(lpCriticalSection), CSRecursion(lpCriticalSection));
}

DLLEXPORT_FUNC(WINBOOL, TryEnterCriticalSection, (LPCRITICAL_SECTION lpCriticalSection)) {
  return Engine().TryEnterCriticalSection(CSWord(lpCriticalSection), CSOwner(lpCriticalSection), CSRecursion(lpCriticalSection));
}

DLLEXPORT_FUNC(void, DeleteCriticalSection, (LPCRITICAL_SECTION lpCriticalSection)) { }

DLLEXPORT_FUNC(void, InitializeConditionVariable, (PCONDITION_VARIABLE ConditionVariable)) {
  ConditionVariable->Ptr = nullptr;
}

DLLEXPORT_FUNC(void, WakeConditionVariable, (PCONDITION_VARIABLE ConditionVariable)) {
  Engine().WakeConditionVariable(Word(ConditionVariable));
}

DLLEXPORT_FUNC(void, WakeAllConditionVariable, (PCONDITION_VARIABLE ConditionVariable)) {
  Engine().WakeAllConditionVariable(Word(ConditionVariable));
}

DLLEXPORT_FUNC(WINBOOL, SleepConditionVariableSRW, (PCONDITION_VARIABLE ConditionVariable, PSRWLOCK SRWLock, DWORD dwMilliseconds, ULONG Flags)) {
  const bool HasTimeout = dwMilliseconds != INFINITE;
  const int64_t RelativeTimeout100ns = HasTimeout ? static_cast<int64_t>(dwMilliseconds) * -10000 : 0;
  const bool Shared = (Flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
  if (!Engine().SleepConditionVariableSRW(Word(ConditionVariable), Word(SRWLock), HasTimeout, RelativeTimeout100ns, Shared)) {
    SetLastError(ERROR_TIMEOUT);
    return FALSE;
  }
  return TRUE;
}

DLLEXPORT_FUNC(WINBOOL, InitOnceExecuteOnce, (PINIT_ONCE InitOnce, PINIT_ONCE_FN InitFn, void* Parameter, void** Context)) {
  return !RtlRunOnceExecuteOnce(InitOnce, reinterpret_cast<PRTL_RUN_ONCE_INIT_FN>(InitFn), Parameter, Context);
}

DLLEXPORT_FUNC(DWORD, WaitForSingleObjectEx, (HANDLE hHandle, DWORD dwMilliseconds, WINBOOL bAlertable)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(HANDLE, GetProcessHeap, ()) {
  return GetCurrentPEB()->ProcessHeap;
}

DLLEXPORT_FUNC(DWORD, GetCurrentProcessId, ()) {
  return static_cast<DWORD>(reinterpret_cast<uintptr_t>(GetCurrentTEB()->ClientId.UniqueProcess));
}

DLLEXPORT_FUNC(DWORD, GetCurrentThreadId, ()) {
  return static_cast<DWORD>(reinterpret_cast<uintptr_t>(GetCurrentTEB()->ClientId.UniqueThread));
}

DLLEXPORT_FUNC(DWORD, GetThreadId, (HANDLE Thread)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(HANDLE, GetCurrentProcess, ()) {
  return NtCurrentProcess();
}

DLLEXPORT_FUNC(HANDLE, GetCurrentThread, ()) {
  return NtCurrentThread();
}

DLLEXPORT_FUNC(DWORD, GetCurrentProcessorNumber, ()) {
  return NtGetCurrentProcessorNumber();
}

DLLEXPORT_FUNC(WINBOOL, SwitchToThread, ()) {
  // Same as kernelbase: yield without parking the thread (no NtWaitForAlertByThreadId).
  return NtYieldExecution() != STATUS_NO_YIELD_PERFORMED;
}

DLLEXPORT_FUNC(void, Sleep, (DWORD dwMilliseconds)) {
  LARGE_INTEGER Time;
  Time.QuadPart = FEXCore::Utils::WinSyncSHM::ComputeWinSleepTimeout100ns(dwMilliseconds);
  NtDelayExecution(false, &Time);
}
