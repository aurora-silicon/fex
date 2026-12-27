// SPDX-License-Identifier: MIT
#define NTDDI_VERSION 0x0A000005
#define WINAPI
#define WINBASEAPI

#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cerrno>
#include <winternl.h>
#include <windows.h>
#include <processenv.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include "../Priv.h"

#ifndef _M_ARM64EC
namespace {
void* WOW64LowestStartingAddress;

void InitBasicInfo() {
  SYSTEM_BASIC_INFORMATION BasicInfo {};
  NtQuerySystemInformation(SystemEmulationBasicInformation, &BasicInfo, sizeof(BasicInfo), nullptr);
  WOW64LowestStartingAddress = reinterpret_cast<void*>(BasicInfo.HighestUserAddress & ~(BasicInfo.AllocationGranularity - 1));
}

__attribute__((used, section(".CRT$FEXH"))) void (*_InitBasicInfo)(void) = InitBasicInfo;

MEM_ADDRESS_REQUIREMENTS MakeWOW64AddressReqs() {
  MEM_ADDRESS_REQUIREMENTS Reqs {};
  Reqs.LowestStartingAddress = WOW64LowestStartingAddress;
  return Reqs;
}

// Outlined so the common ParameterCount == 0 and fixed-BaseAddress paths avoid a 1 KiB stack frame.
[[gnu::noinline]] NTSTATUS AllocateVirtualMemoryExMergedWOW64(HANDLE TargetProcess, void** BaseAddress, SIZE_T* Size, ULONG AllocationType,
                                                              ULONG PageProtection, MEM_EXTENDED_PARAMETER* ExtendedParameters,
                                                              ULONG ParameterCount) {
  MEM_EXTENDED_PARAMETER NewExtParams[FEXCore::WinRuntime::MAX_EXTENDED_PARAMETERS + 1];
  memcpy(NewExtParams, ExtendedParameters, ParameterCount * sizeof(MEM_EXTENDED_PARAMETER));

  MEM_ADDRESS_REQUIREMENTS AddrReq = MakeWOW64AddressReqs();
  ULONG NewParamCount = ParameterCount;
  bool Merged = false;
  for (ULONG i = 0; i < ParameterCount; ++i) {
    if (NewExtParams[i].Type == MemExtendedParameterAddressRequirements && NewExtParams[i].Pointer) {
      const auto* CallerReq = reinterpret_cast<const MEM_ADDRESS_REQUIREMENTS*>(NewExtParams[i].Pointer);
      if (CallerReq->LowestStartingAddress &&
          reinterpret_cast<uintptr_t>(CallerReq->LowestStartingAddress) > reinterpret_cast<uintptr_t>(AddrReq.LowestStartingAddress)) {
        AddrReq.LowestStartingAddress = CallerReq->LowestStartingAddress;
      }
      AddrReq.HighestEndingAddress = CallerReq->HighestEndingAddress;
      AddrReq.Alignment = CallerReq->Alignment;
      NewExtParams[i].Pointer = &AddrReq;
      Merged = true;
      break;
    }
  }
  if (!Merged) {
    // Zero-initialize the appended entry so its Reserved bits stay 0.
    NewExtParams[NewParamCount] = {};
    NewExtParams[NewParamCount].Type = MemExtendedParameterAddressRequirements;
    NewExtParams[NewParamCount].Pointer = &AddrReq;
    ++NewParamCount;
  }

  return NtAllocateVirtualMemoryEx(TargetProcess, BaseAddress, Size, AllocationType, PageProtection, NewExtParams, NewParamCount);
}
} // namespace
#endif

DLLEXPORT_FUNC(void*, VirtualAlloc, (void* lpAddress, SIZE_T dwSize, DWORD flAllocationType, DWORD flProtect)) {
  NTSTATUS Status;
#ifndef _M_ARM64EC
  if (!lpAddress) {
    // Add address requirements for WOW64 to limit allocations to outside the 32-bit user address space
    MEM_EXTENDED_PARAMETER ExtParam {};
    MEM_ADDRESS_REQUIREMENTS AddrReq = MakeWOW64AddressReqs();

    ExtParam.Type = MemExtendedParameterAddressRequirements;
    ExtParam.Pointer = &AddrReq;

    Status = NtAllocateVirtualMemoryEx(NtCurrentProcess(), &lpAddress, &dwSize, flAllocationType, flProtect, &ExtParam, 1);
  } else {
#endif
    Status = NtAllocateVirtualMemory(NtCurrentProcess(), &lpAddress, 0, &dwSize, flAllocationType, flProtect);
#ifndef _M_ARM64EC
  }
#endif
  if (Status) [[unlikely]] {
    SetLastError(RtlNtStatusToDosError(Status));
    return nullptr;
  }
  return lpAddress;
}

DLLEXPORT_FUNC(SIZE_T, VirtualQuery, (LPCVOID lpAddress, PMEMORY_BASIC_INFORMATION lpBuffer, SIZE_T dwLength)) {
  SIZE_T WrittenSize;
  NTSTATUS Status =
    NtQueryVirtualMemory(NtCurrentProcess(), lpAddress, MemoryBasicInformation, reinterpret_cast<void*>(lpBuffer), dwLength, &WrittenSize);
  if (Status) [[unlikely]] {
    SetLastError(RtlNtStatusToDosError(Status));
    return 0;
  }
  return WrittenSize;
}

DLLEXPORT_FUNC(WINBOOL, VirtualProtect, (void* lpAddress, SIZE_T dwSize, DWORD flNewProtect, PDWORD lpflOldProtect)) {
  return WinAPIReturn(NtProtectVirtualMemory(NtCurrentProcess(), &lpAddress, &dwSize, flNewProtect, lpflOldProtect));
}

DLLEXPORT_FUNC(void*, VirtualAlloc2,
               (HANDLE Process, void* BaseAddress, SIZE_T Size, ULONG AllocationType, ULONG PageProtection,
                MEM_EXTENDED_PARAMETER* ExtendedParameters, ULONG ParameterCount)) {
  const HANDLE TargetProcess = Process ? Process : NtCurrentProcess();
  NTSTATUS Status;
#ifndef _M_ARM64EC
  if (!BaseAddress) {
    if (ParameterCount == 0) {
      MEM_EXTENDED_PARAMETER ExtParam {};
      MEM_ADDRESS_REQUIREMENTS AddrReq = MakeWOW64AddressReqs();
      ExtParam.Type = MemExtendedParameterAddressRequirements;
      ExtParam.Pointer = &AddrReq;
      Status = NtAllocateVirtualMemoryEx(TargetProcess, &BaseAddress, &Size, AllocationType, PageProtection, &ExtParam, 1);
    } else if (!FEXCore::WinRuntime::ValidateVirtualAlloc2Params(ExtendedParameters, ParameterCount)) [[unlikely]] {
      SetLastError(ERROR_INVALID_PARAMETER);
      return nullptr;
    } else {
      Status = AllocateVirtualMemoryExMergedWOW64(TargetProcess, &BaseAddress, &Size, AllocationType, PageProtection, ExtendedParameters,
                                                  ParameterCount);
    }
  } else {
#endif
    Status = NtAllocateVirtualMemoryEx(TargetProcess, &BaseAddress, &Size, AllocationType, PageProtection, ExtendedParameters, ParameterCount);
#ifndef _M_ARM64EC
  }
#endif
  if (Status) [[unlikely]] {
    SetLastError(RtlNtStatusToDosError(Status));
    return nullptr;
  }
  return BaseAddress;
}

DLLEXPORT_FUNC(WINBOOL, VirtualFree, (void* lpAddress, SIZE_T dwSize, DWORD dwFreeType)) {
  return WinAPIReturn(NtFreeVirtualMemory(NtCurrentProcess(), &lpAddress, &dwSize, dwFreeType));
}

DLLEXPORT_FUNC(WINBOOL, FlushInstructionCache, (HANDLE hProcess, const void* lpBaseAddress, SIZE_T dwSize)) {
  return WinAPIReturn(NtFlushInstructionCache(hProcess, const_cast<void*>(lpBaseAddress), dwSize));
}

DLLEXPORT_FUNC(DWORD, FlsAlloc, (PFLS_CALLBACK_FUNCTION lpCallback)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(void*, FlsGetValue, (DWORD dwFlsIndex)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(WINBOOL, FlsSetValue, (DWORD dwFlsIndex, void* lpFlsData)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(WINBOOL, FlsFree, (DWORD dwFlsIndex)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(HLOCAL, LocalFree, (HLOCAL hMem)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(DWORD, TlsAlloc, ()) {
  RtlAcquirePebLock();

  // Cannot use expansion slots or FLS here, as they would be freed before FEX can cleanup.
  DWORD Slot = RtlFindClearBitsAndSet(GetCurrentPEB()->TlsBitmap, 1, 1);
  if (FEXCore::WinRuntime::IsValidTlsSlot(Slot)) {
    GetCurrentTEB()->TlsSlots[Slot] = nullptr;
  } else {
    Slot = TLS_OUT_OF_INDEXES;
  }
  RtlReleasePebLock();
  if (Slot == TLS_OUT_OF_INDEXES) {
    SetLastError(ERROR_NO_MORE_ITEMS);
  }
  return Slot;
}

DLLEXPORT_FUNC(void*, TlsGetValue, (DWORD dwTlsIndex)) {
  if (!FEXCore::WinRuntime::IsValidTlsSlot(dwTlsIndex)) [[unlikely]] {
    SetLastError(ERROR_INVALID_PARAMETER);
    return nullptr;
  }
  // Unlike the Windows function, this leaves the last error alone. FEX calls it while it handles guest exceptions, and on ARM64EC
  // the guest reads the same TEB field.
  return GetCurrentTEB()->TlsSlots[dwTlsIndex];
}

DLLEXPORT_FUNC(WINBOOL, TlsSetValue, (DWORD dwTlsIndex, void* lpTlsValue)) {
  if (!FEXCore::WinRuntime::IsValidTlsSlot(dwTlsIndex)) [[unlikely]] {
    SetLastError(ERROR_INVALID_PARAMETER);
    return FALSE;
  }
  GetCurrentTEB()->TlsSlots[dwTlsIndex] = lpTlsValue;
  return TRUE;
}

DLLEXPORT_FUNC(WINBOOL, TlsFree, (DWORD dwTlsIndex)) {
  if (!FEXCore::WinRuntime::IsValidTlsSlot(dwTlsIndex)) {
    SetLastError(ERROR_INVALID_PARAMETER);
    return FALSE;
  }
  RtlAcquirePebLock();

  RtlClearBits(GetCurrentPEB()->TlsBitmap, dwTlsIndex, 1);
  NTSTATUS Status = NtSetInformationThread(NtCurrentThread(), ThreadZeroTlsCell, &dwTlsIndex, sizeof(dwTlsIndex));
  RtlReleasePebLock();
  return WinAPIReturn(Status);
}
