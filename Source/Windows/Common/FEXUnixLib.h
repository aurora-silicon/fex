// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/EnumUtils.h>
#include "../UnixLib/FEXUnixLib.h"
#include "wine/unixlib.h"

namespace FEX::Windows::UnixLib {
extern decltype(__wine_unix_call_dispatcher) UnixCallDispatcher;
extern unixlib_handle_t UnixLibHandle;

inline NTSTATUS Call(FEXUnixLibFunctions code, void* args) {
  if (!UnixCallDispatcher) {
    return STATUS_NOT_SUPPORTED;
  }

  return UnixCallDispatcher(UnixLibHandle, FEXCore::ToUnderlying(code), args);
}

bool Init(HMODULE NtDll);
bool Available();

/**
 * @brief Tries to enable hardware TSO if supported.
 *
 * @return true if hardware TSO is supported and enabled.
 */
bool TryEnableHardwareTSO();

/**
 * @brief Tries to enable kernel unaligned atomic handling if supported.
 *
 * @param Flags Which unaligned types to enable
 *
 * @return true if the flags were enabled
 */
bool SetKernelUnalignedAtomicControl(uint64_t Flags);

void VirtualTHPControl(const void* Ptr, size_t Size, FEXCore::Allocator::THPControl Control);
void VirtualAdviseCold(const void* Ptr, size_t Size);
bool VirtualMadviseDontNeed(const void* Ptr, size_t Size);
void VirtualName(const char* Name, const void* Ptr, size_t Size);

struct SHMSlotResult {
  void* SHMBase;
  uint32_t MappedSize;
};
SHMSlotResult AllocateSHMSlots(void* SHMBase, uint32_t MapSize, uint32_t MaxSize);
void DeleteSHMStatsFile();

void* MapFile(HANDLE FileHandle, uint64_t MapSize);
void UnmapFile(void* Address, uint64_t MapSize);
void AdviseRandomAccess(void* Address, uint64_t MapSize);

// Returns the process pid when unixlib is available.
// Or returns the process ID otherwise.
uint32_t GetPID();

// Returns true if the system supports CPU Index in TPIDRRO
bool SupportsTPIDRRO_CPU();

// Probes HWCAP3_APPLE_APFLG and enables PR_AURORA_SET_X86_FLAGS on the current thread
// if supported by the loaded companion Unix library.
bool TryEnableAPFLG();

// Disables PR_AURORA_SET_X86_FLAGS on the current thread if supported by the loaded
// companion Unix library.
bool DisableAPFLG();

// Detects the underlying Linux host page size (e.g. 4096, 16384, or 65536) without changing
// the FEXUnixLibFunctions ABI: probes page alignment via existing Madvise(MADV_NORMAL), with
// fallback to Wine's \??\unix\proc\self\auxv AT_PAGESZ and finally FEX_PAGE_SIZE (4096).
size_t DetectHostPageSize();

// Reads Linux-emulated ARM64 ID_AA64* / CTR_EL0 / MIDR_EL1 registers directly via
// the companion Unix library when running under Wine.
bool GetCPUFeatureRegisters(FEXUnixLib_CPUFeatureRegisters* Out);

} // namespace FEX::Windows::UnixLib
