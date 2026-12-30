// SPDX-License-Identifier: MIT
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/WinInvalidationHelpers.h>

#include <array>
#include <cstdint>
#include <windef.h>
#include <winbase.h>
#define __WINESRC__
#include <winternl.h>
#include <libloaderapi.h>
#include "FEXUnixLib.h"
#include "Priv.h"

#define PR_SET_VMA 0x53564d41
#define PR_SET_VMA_ANON_NAME 0

#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_DONTNEED 4
#define MADV_HUGEPAGE 14
#define MADV_NOHUGEPAGE 15
#define MADV_COLD 20

extern "C" IMAGE_DOS_HEADER __ImageBase;

namespace FEX::Windows::UnixLib {
static bool SupportsVirtualName {true};
static uint32_t MaxFunctionCount {};
unixlib_handle_t UnixLibHandle {};

decltype(__wine_unix_call_dispatcher) UnixCallDispatcher {};

using wine_server_handle_to_fd_t = NTSTATUS(CDECL*)(HANDLE, unsigned int, int*, unsigned int*);
static wine_server_handle_to_fd_t WineServerHandleToFd {};

#ifdef ARCHITECTURE_arm64ec
// On ARM64EC, indirect calls go through __os_arm64x_dispatch_icall which invokes
// FEX's custom call checker. Use a naked trampoline to bypass the dispatch mechanism
// and call the unix dispatcher directly via a register branch.
static decltype(__wine_unix_call_dispatcher) UnixCallDispatcherDirect {};

static NTSTATUS __attribute__((naked)) TrampolineCall(unixlib_handle_t, unsigned int, void*) {
  asm(R"(
  adrp x16, %[Displace];
  ldr x16, [x16, #:lo12:%[Displace]]
  br x16
  )" ::[Displace] "S"(&UnixCallDispatcherDirect)
      : "memory");
}
#endif
bool Init(HMODULE NtDll) {
  UnixLibHandle = 0;
  MaxFunctionCount = 0;

  const auto Sym = GetProcAddress(NtDll, "__wine_unix_call_dispatcher");
  WineServerHandleToFd = reinterpret_cast<wine_server_handle_to_fd_t>(GetProcAddress(NtDll, "wine_server_handle_to_fd"));

  if (!Sym) {
    return false;
  }

  auto TryNewWineMethod = []() {
#ifdef ARCHITECTURE_arm64ec
    auto Name = InitUnicodeString(L"libarm64ecfex");
#else
    auto Name = InitUnicodeString(L"libwow64fex");
#endif

    // Not supported in Proton at all, but supported in upstream WINE.
    uint64_t Result[2];
    if (NtQueryVirtualMemory(NtCurrentProcess(), &Name, MemoryWineLoadUnixLibByName, Result, sizeof(Result), nullptr)) {
      return false;
    }

    // Result[0] = unixlib_module_t
    // Result[1] = unixlib_handle_t
    // Module is ignored as it's only used to unload.
    UnixLibHandle = Result[1];
    return true;
  };

  auto TryOldWineMethod = []() {
    // Supported in Proton 11 and Experimental (2026-06-26).
    return NtQueryVirtualMemory(NtCurrentProcess(), &__ImageBase, MemoryWineUnixFuncs, &UnixLibHandle, sizeof(UnixLibHandle), nullptr) == 0;
  };

  if (!TryNewWineMethod() && !TryOldWineMethod()) {
    return false;
  }

#ifdef ARCHITECTURE_arm64ec
  UnixCallDispatcherDirect = *reinterpret_cast<decltype(__wine_unix_call_dispatcher)*>(Sym);
  UnixCallDispatcher = TrampolineCall;
#else
  UnixCallDispatcher = *reinterpret_cast<decltype(__wine_unix_call_dispatcher)*>(Sym);
#endif

  FEXUnixLib_GetPIDQuery Query {
    .Result = FEX_UNIXLIB_QUERY_MAGIC,
    .MaxFunction = 0,
  };
  if (Call(FEXUnixLibFunctions::GetPID, &Query) == STATUS_SUCCESS && Query.MaxFunction > FEXCore::ToUnderlying(FEXUnixLibFunctions::GetPID)) {
    MaxFunctionCount = Query.MaxFunction;
  } else {
    // Older companion .so libraries without capability negotiation only guarantee ordinals up to GetPID.
    MaxFunctionCount = FEXCore::ToUnderlying(FEXUnixLibFunctions::GetPID) + 1;
  }

  // Give a log saying that the unix lib was loaded.
  LogMan::Msg::IFmt("FEX: Loaded FEXUnixLib");
  return true;
}

bool Available() {
  return UnixLibHandle != 0;
}

static bool SupportsFunction(FEXUnixLibFunctions Func) {
  return Available() && FEXCore::ToUnderlying(Func) < MaxFunctionCount;
}

bool TryEnableHardwareTSO() {
  if (!Available()) {
    return false;
  }

  FEXUnixLib_SetHardwareTSOControlArgs Args {
    .Enable = true,
  };

  return Call(FEXUnixLibFunctions::SetHardwareTSOControl, &Args) == STATUS_SUCCESS;
}

bool SetKernelUnalignedAtomicControl(uint64_t Flags) {
  if (!Available()) {
    return false;
  }

  FEXUnixLib_SetKernelUnalignedAtomicControl Args {
    .Flags = Flags,
  };

  return Call(FEXUnixLibFunctions::SetKernelUnalignedAtomicControl, &Args) == STATUS_SUCCESS;
}

void VirtualTHPControl(const void* Ptr, size_t Size, FEXCore::Allocator::THPControl Control) {
  if (!Available()) {
    return;
  }

  FEXUnixLib_Madvise Args {
    .Addr = Ptr,
    .Size = Size,
    .Advise = Control == FEXCore::Allocator::THPControl::Disable ? MADV_NOHUGEPAGE : MADV_HUGEPAGE,
  };

  Call(FEXUnixLibFunctions::Madvise, &Args);
}

void VirtualAdviseCold(const void* Ptr, size_t Size) {
  if (!Available() || !Ptr || Size == 0) {
    return;
  }

  FEXUnixLib_Madvise Args {
    .Addr = Ptr,
    .Size = Size,
    .Advise = MADV_COLD,
  };

  Call(FEXUnixLibFunctions::Madvise, &Args);
}

bool VirtualMadviseDontNeed(const void* Ptr, size_t Size) {
  if (!Available() || !FEXCore::Allocator::IsMadviseDontNeedRangeAligned(Ptr, Size)) {
    return false;
  }

  FEXUnixLib_Madvise Args {
    .Addr = Ptr,
    .Size = Size,
    .Advise = MADV_DONTNEED,
  };

  return Call(FEXUnixLibFunctions::Madvise, &Args) == STATUS_SUCCESS;
}

void VirtualName(const char* Name, const void* Ptr, size_t Size) {
  if (!SupportsVirtualName || !Available()) {
    return;
  }

  FEXUnixLib_SetVMAName Args {
    .Addr = Ptr,
    .Size = Size,
    .Name = Name,
  };

  if (Call(FEXUnixLibFunctions::SetVMAName, &Args) != STATUS_SUCCESS) {
    SupportsVirtualName = false;
  }
}

SHMSlotResult AllocateSHMSlots(void* SHMBase, uint32_t MapSize, uint32_t MaxSize) {
  if (!Available()) {
    return {};
  }

  FEXUnixLib_GetSHMStatsVMA Args {
    .SHMBase = SHMBase,
    .MapSize = MapSize,
    .MaxSize = MaxSize,
  };

  if (Call(FEXUnixLibFunctions::GetSHMStatsVMA, &Args) == STATUS_SUCCESS) {
    return {
      .SHMBase = Args.SHMBase,
      .MappedSize = Args.MapSize,
    };
  }

  return {};
}

void DeleteSHMStatsFile() {
  if (!Available()) {
    return;
  }

  Call(FEXUnixLibFunctions::DeleteSHMStatsFile, nullptr);
}

void* MapFile(HANDLE FileHandle, uint64_t MapSize) {
  // An older companion cannot release a retired generation. Use file reads there.
  if (SupportsFunction(FEXUnixLibFunctions::UnmapFile) && WineServerHandleToFd) {
    FEXUnixLib_MapFile Args {
      .FD = -1,
      .MapSize = MapSize,
    };

    // this is a dup equivalent
    auto Result = WineServerHandleToFd(FileHandle, FILE_READ_DATA, &Args.FD, nullptr);
    if (Result != STATUS_SUCCESS || Args.FD == -1) {
      return nullptr;
    }

    if (Call(FEXUnixLibFunctions::MapFile, &Args) == STATUS_SUCCESS) {
      return Args.Result;
    }
  }

  return nullptr;
}

void UnmapFile(void* Address, uint64_t MapSize) {
  FEXUnixLib_UnmapFile Args {Address, MapSize};
  Call(FEXUnixLibFunctions::UnmapFile, &Args);
}

void AdviseRandomAccess(void* Address, uint64_t MapSize) {
  FEXUnixLib_Madvise Args {
    .Addr = Address,
    .Size = MapSize,
    .Advise = MADV_RANDOM,
  };
  Call(FEXUnixLibFunctions::Madvise, &Args);
}

uint32_t GetPID() {
  if (Available()) {
    FEXUnixLib_GetPID Args {};
    Call(FEXUnixLibFunctions::GetPID, &Args);
    return Args.Result;
  }

  return GetCurrentProcessId();
}

bool SupportsTPIDRRO_CPU() {
  if (SupportsFunction(FEXUnixLibFunctions::CheckSupportsTPIDRRO_CPU)) {
    FEXUnixLib_CheckSupportsTPIDRRO_CPU Args {};
    if (Call(FEXUnixLibFunctions::CheckSupportsTPIDRRO_CPU, &Args) == STATUS_SUCCESS) {
      // 1 means supports, anything else is unsupported.
      return Args.Result == 1;
    }
  }

  return false;
}

bool TryEnableAPFLG() {
  if (!SupportsFunction(FEXUnixLibFunctions::SetAPFLGControl)) {
    return false;
  }

  FEXUnixLib_SetAPFLGControlArgs Args {
    .Enable = true,
  };
  return Call(FEXUnixLibFunctions::SetAPFLGControl, &Args) == STATUS_SUCCESS;
}

bool DisableAPFLG() {
  if (!SupportsFunction(FEXUnixLibFunctions::SetAPFLGControl)) {
    return false;
  }

  FEXUnixLib_SetAPFLGControlArgs Args {
    .Enable = false,
  };
  return Call(FEXUnixLibFunctions::SetAPFLGControl, &Args) == STATUS_SUCCESS;
}

size_t DetectHostPageSize() {
  if (Available()) {
    static constexpr size_t ProbeAllocSize = 256ULL * 1024;
    if (void* Ptr = ::VirtualAlloc(nullptr, ProbeAllocSize, MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN, PAGE_READONLY)) {
      const uint64_t RawAddr = reinterpret_cast<uintptr_t>(Ptr);
      const uint64_t AlignedBase = (RawAddr + 0xFFFFULL) & ~0xFFFFULL;
      const uint64_t Probed = FEXCore::WinInvalidation::ProbeHostPageSize(AlignedBase, [](uint64_t Addr, uint64_t Size) {
        FEXUnixLib_Madvise Args {
          .Addr = reinterpret_cast<const void*>(Addr),
          .Size = static_cast<size_t>(Size),
          .Advise = MADV_NORMAL,
        };
        return Call(FEXUnixLibFunctions::Madvise, &Args) == STATUS_SUCCESS;
      });
      ::VirtualFree(Ptr, 0, MEM_RELEASE);
      if (Probed != 0) {
        return static_cast<size_t>(Probed);
      }
    }
  }

  // Fallback when FEXUnixLib is unavailable (e.g. Wine without companion .so):
  // read AT_PAGESZ from Linux /proc/self/auxv via Wine's \??\unix namespace.
  UNICODE_STRING Path = InitUnicodeString(L"\\??\\unix\\proc\\self\\auxv");
  OBJECT_ATTRIBUTES Attr;
  InitializeObjectAttributes(&Attr, &Path, OBJ_CASE_INSENSITIVE, nullptr, nullptr);
  IO_STATUS_BLOCK IOSB {};
  HANDLE RawHandle = nullptr;
  if (NT_SUCCESS(NtOpenFile(&RawHandle, FILE_READ_DATA | SYNCHRONIZE, &Attr, &IOSB, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE))) {
    std::array<uint8_t, 4096> Buffer {};
    size_t TotalRead = 0;
    uint64_t Found = 0;
    while (TotalRead < Buffer.size()) {
      IO_STATUS_BLOCK ReadIOSB {};
      const NTSTATUS Status = NtReadFile(RawHandle, nullptr, nullptr, nullptr, &ReadIOSB, Buffer.data() + TotalRead,
                                         static_cast<ULONG>(Buffer.size() - TotalRead), nullptr, nullptr);
      if (!NT_SUCCESS(Status) || ReadIOSB.Information == 0) {
        break;
      }
      TotalRead += ReadIOSB.Information;
      Found = FEXCore::WinInvalidation::ParseLinuxAuxvPageSize(Buffer.data(), TotalRead);
      if (Found != 0) {
        break;
      }
    }
    NtClose(RawHandle);
    if (Found != 0) {
      return static_cast<size_t>(Found);
    }
  }

  return FEXCore::Utils::FEX_PAGE_SIZE;
}

bool GetCPUFeatureRegisters(FEXUnixLib_CPUFeatureRegisters* Out) {
  if (!Out || !SupportsFunction(FEXUnixLibFunctions::GetCPUFeatureRegisters)) {
    return false;
  }

  *Out = {};
  return Call(FEXUnixLibFunctions::GetCPUFeatureRegisters, Out) == STATUS_SUCCESS;
}

} // namespace FEX::Windows::UnixLib
