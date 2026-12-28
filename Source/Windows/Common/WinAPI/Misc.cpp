// SPDX-License-Identifier: MIT
#define NTDDI_VERSION 0x0A000005
#define WINAPI
#define WINBASEAPI

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cerrno>
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#include <arm_neon.h>
#endif
#include <ntstatus.h>
#include <winternl.h>
#include <windows.h>
#include <processenv.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include "../Priv.h"

namespace {
std::atomic<int64_t> CachedQpcFrequency {0};
std::atomic<uint32_t> CachedSystemInfoState {0};
SYSTEM_INFO CachedSystemInfo {};

// Converts short ASCII strings into a stack-backed UNICODE_STRING without heap allocation,
// falling back to RtlCreateUnicodeStringFromAsciiz for non-ASCII or long strings.
class StackOrHeapUnicodeString {
public:
  explicit StackOrHeapUnicodeString(const char* AStr) {
    if (!AStr) {
      return;
    }

    size_t Len = 0;
    while (Len < StackCap - 1) {
      const unsigned char Ch = static_cast<unsigned char>(AStr[Len]);
      if (Ch >= 0x80) [[unlikely]] {
        Owned = true;
        RtlCreateUnicodeStringFromAsciiz(&Str, AStr);
        return;
      }
      StackBuf[Len] = static_cast<wchar_t>(Ch);
      if (Ch == 0) {
        Str.Length = static_cast<USHORT>(Len * sizeof(wchar_t));
        Str.MaximumLength = static_cast<USHORT>((Len + 1) * sizeof(wchar_t));
        Str.Buffer = StackBuf;
        return;
      }
      ++Len;
    }

    Owned = true;
    RtlCreateUnicodeStringFromAsciiz(&Str, AStr);
  }

  ~StackOrHeapUnicodeString() {
    if (Owned) [[unlikely]] {
      RtlFreeUnicodeString(&Str);
    }
  }

  StackOrHeapUnicodeString(const StackOrHeapUnicodeString&) = delete;
  StackOrHeapUnicodeString& operator=(const StackOrHeapUnicodeString&) = delete;

  UNICODE_STRING* operator->() {
    return &Str;
  }

  UNICODE_STRING& operator*() {
    return Str;
  }

private:
  static constexpr size_t StackCap = 256;
  UNICODE_STRING Str {};
  bool Owned {false};
  wchar_t StackBuf[StackCap];
};

static bool IsPureAsciiBytes(const char* Src, uint32_t Size) {
  uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  if (Size >= 16) {
    uint8x16_t OrAcc = vdupq_n_u8(0);
    for (; i + 16 <= Size; i += 16) {
      OrAcc = vorrq_u8(OrAcc, vld1q_u8(reinterpret_cast<const uint8_t*>(Src + i)));
    }
    const uint64x2_t Lanes = vreinterpretq_u64_u8(OrAcc);
    if (((vgetq_lane_u64(Lanes, 0) | vgetq_lane_u64(Lanes, 1)) & 0x8080'8080'8080'8080ULL) != 0) {
      return false;
    }
  }
#endif
  uint64_t OrWord = 0;
  for (; i + 8 <= Size; i += 8) {
    uint64_t Chunk;
    memcpy(&Chunk, Src + i, sizeof(Chunk));
    OrWord |= Chunk;
  }
  if ((OrWord & 0x8080'8080'8080'8080ULL) != 0) {
    return false;
  }
  uint32_t OrTail = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; i < Size; ++i) {
    OrTail |= static_cast<unsigned char>(Src[i]);
  }
  return (OrTail & 0x80U) == 0;
}

static bool TryWidenPureAscii(const char* Src, uint32_t Size, wchar_t* Dst) {
  uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  if (Size >= 16) {
    uint8x16_t OrAcc = vdupq_n_u8(0);
    for (; i + 16 <= Size; i += 16) {
      const uint8x16_t V = vld1q_u8(reinterpret_cast<const uint8_t*>(Src + i));
      OrAcc = vorrq_u8(OrAcc, V);
      vst1q_u16(reinterpret_cast<uint16_t*>(Dst + i), vmovl_u8(vget_low_u8(V)));
      vst1q_u16(reinterpret_cast<uint16_t*>(Dst + i + 8), vmovl_u8(vget_high_u8(V)));
    }
    const uint64x2_t Lanes = vreinterpretq_u64_u8(OrAcc);
    if (((vgetq_lane_u64(Lanes, 0) | vgetq_lane_u64(Lanes, 1)) & 0x8080'8080'8080'8080ULL) != 0) {
      return false;
    }
  }
#endif
  uint32_t OrTail = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; i < Size; ++i) {
    const unsigned char Ch = static_cast<unsigned char>(Src[i]);
    OrTail |= Ch;
    Dst[i] = static_cast<wchar_t>(Ch);
  }
  return (OrTail & 0x80U) == 0;
}

static bool IsPureAsciiWide(const wchar_t* Src, uint32_t Chars) {
  uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  if (Chars >= 8) {
    uint16x8_t OrAcc = vdupq_n_u16(0);
    for (; i + 8 <= Chars; i += 8) {
      OrAcc = vorrq_u16(OrAcc, vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i)));
    }
    const uint64x2_t Lanes = vreinterpretq_u64_u16(OrAcc);
    if (((vgetq_lane_u64(Lanes, 0) | vgetq_lane_u64(Lanes, 1)) & 0xFF80'FF80'FF80'FF80ULL) != 0) {
      return false;
    }
  }
#endif
  uint32_t OrTail = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; i < Chars; ++i) {
    OrTail |= static_cast<uint16_t>(Src[i]);
  }
  return (OrTail & 0xFF80U) == 0;
}

static void NarrowPureAsciiUnchecked(const wchar_t* Src, uint32_t Chars, char* Dst) {
  uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  for (; i + 16 <= Chars; i += 16) {
    const uint16x8_t V0 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i));
    const uint16x8_t V1 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i + 8));
    vst1q_u8(reinterpret_cast<uint8_t*>(Dst + i), vcombine_u8(vmovn_u16(V0), vmovn_u16(V1)));
  }
  for (; i + 8 <= Chars; i += 8) {
    const uint16x8_t V0 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i));
    vst1_u8(reinterpret_cast<uint8_t*>(Dst + i), vmovn_u16(V0));
  }
#endif
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; i < Chars; ++i) {
    Dst[i] = static_cast<char>(Src[i]);
  }
}

static bool TryNarrowPureAscii(const wchar_t* Src, uint32_t Chars, char* Dst) {
  uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  if (Chars >= 8) {
    uint16x8_t OrAcc = vdupq_n_u16(0);
    for (; i + 16 <= Chars; i += 16) {
      const uint16x8_t V0 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i));
      const uint16x8_t V1 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i + 8));
      OrAcc = vorrq_u16(OrAcc, vorrq_u16(V0, V1));
      vst1q_u8(reinterpret_cast<uint8_t*>(Dst + i), vcombine_u8(vmovn_u16(V0), vmovn_u16(V1)));
    }
    for (; i + 8 <= Chars; i += 8) {
      const uint16x8_t V0 = vld1q_u16(reinterpret_cast<const uint16_t*>(Src + i));
      OrAcc = vorrq_u16(OrAcc, V0);
      vst1_u8(reinterpret_cast<uint8_t*>(Dst + i), vmovn_u16(V0));
    }
    const uint64x2_t Lanes = vreinterpretq_u64_u16(OrAcc);
    if (((vgetq_lane_u64(Lanes, 0) | vgetq_lane_u64(Lanes, 1)) & 0xFF80'FF80'FF80'FF80ULL) != 0) {
      return false;
    }
  }
#endif
  uint32_t OrTail = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; i < Chars; ++i) {
    const uint16_t Ch = static_cast<uint16_t>(Src[i]);
    OrTail |= Ch;
    Dst[i] = static_cast<char>(Ch);
  }
  return (OrTail & 0xFF80U) == 0;
}

[[gnu::noinline, gnu::cold]]
static int MultiByteToWideCharSlow(LPCCH lpMultiByteStr, uint32_t Size, LPWSTR lpWideCharStr, int cchWideChar) {
  ULONG NeededBytes = 0;
  NTSTATUS Status = RtlMultiByteToUnicodeSize(&NeededBytes, lpMultiByteStr, Size);
  if (!NT_SUCCESS(Status)) {
    SetLastError(RtlNtStatusToDosError(Status));
    return 0;
  }
  if (!cchWideChar) {
    return static_cast<int>(NeededBytes / sizeof(wchar_t));
  }

  const uint64_t DstBytes = static_cast<uint64_t>(cchWideChar) * sizeof(wchar_t);
  if (DstBytes < NeededBytes) {
    SetLastError(ERROR_INSUFFICIENT_BUFFER);
    return 0;
  }

  ULONG Res = 0;
  Status = RtlMultiByteToUnicodeN(lpWideCharStr, static_cast<ULONG>(std::min<uint64_t>(DstBytes, UINT32_MAX)), &Res, lpMultiByteStr, Size);
  if (!NT_SUCCESS(Status)) {
    SetLastError(RtlNtStatusToDosError(Status));
    return 0;
  }
  return static_cast<int>(Res / sizeof(wchar_t));
}

[[gnu::noinline, gnu::cold]]
static int WideCharToMultiByteSlow(LPCWCH lpWideCharStr, uint32_t SizeW, LPSTR lpMultiByteStr, int cbMultiByte, LPBOOL lpUsedDefaultChar) {
  ULONG NeededBytes = 0;
  NTSTATUS Status = RtlUnicodeToMultiByteSize(&NeededBytes, const_cast<wchar_t*>(lpWideCharStr), SizeW);
  if (!NT_SUCCESS(Status)) {
    SetLastError(RtlNtStatusToDosError(Status));
    return 0;
  }
  if (!cbMultiByte) {
    if (lpUsedDefaultChar) {
      *lpUsedDefaultChar = FALSE;
    }
    return static_cast<int>(NeededBytes);
  }

  if (static_cast<ULONG>(cbMultiByte) < NeededBytes) {
    SetLastError(ERROR_INSUFFICIENT_BUFFER);
    return 0;
  }

  ULONG Res = 0;
  Status = RtlUnicodeToMultiByteN(lpMultiByteStr, static_cast<ULONG>(cbMultiByte), &Res, lpWideCharStr, SizeW);
  if (!NT_SUCCESS(Status)) {
    SetLastError(RtlNtStatusToDosError(Status));
    return 0;
  }
  if (lpUsedDefaultChar) {
    *lpUsedDefaultChar = FALSE;
  }
  return static_cast<int>(Res);
}
} // namespace

DLLEXPORT_FUNC(HMODULE, GetModuleHandleA, (LPCSTR lpModuleName)) {
  if (!lpModuleName) {
    return GetModuleHandleW(nullptr);
  }
  StackOrHeapUnicodeString ModuleName {lpModuleName};
  HMODULE Res = nullptr;
  NTSTATUS Status = LdrGetDllHandle(nullptr, 0, &*ModuleName, &Res);
  if (Status) {
    SetLastError(RtlNtStatusToDosError(Status));
    return nullptr;
  }
  return Res;
}

DLLEXPORT_FUNC(HMODULE, GetModuleHandleW, (LPCWSTR lpModuleName)) {
  HMODULE Res = nullptr;
  UNICODE_STRING ModuleName = InitUnicodeString(lpModuleName);

  NTSTATUS Status = LdrGetDllHandle(nullptr, 0, &ModuleName, &Res);
  if (Status) {
    SetLastError(RtlNtStatusToDosError(Status));
    return nullptr;
  }
  return Res;
}

DLLEXPORT_FUNC(FARPROC, GetProcAddress, (HMODULE hModule, LPCSTR lpProcName)) {
  void* Res = nullptr;
  STRING ProcName = InitAnsiString(lpProcName);
  NTSTATUS Status = LdrGetProcedureAddress(hModule, &ProcName, 0, &Res);
  if (Status) {
    SetLastError(RtlNtStatusToDosError(Status));
    return nullptr;
  }
  return reinterpret_cast<FARPROC>(Res);
}

DLLEXPORT_FUNC(void, RaiseException, (DWORD dwExceptionCode, DWORD dwExceptionFlags, DWORD nNumberOfArguments, CONST ULONG_PTR* lpArguments)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(WINBOOL, CloseHandle, (HANDLE hObject)) {
  return WinAPIReturn(NtClose(hObject));
}

DLLEXPORT_FUNC(WINBOOL, QueryPerformanceCounter, (LARGE_INTEGER * lpPerformanceCount)) {
  return RtlQueryPerformanceCounter(lpPerformanceCount);
}

[[gnu::noinline, gnu::cold]]
static WINBOOL QueryPerformanceFrequencySlow(LARGE_INTEGER* lpFrequency) {
  if (!RtlQueryPerformanceFrequency(lpFrequency)) [[unlikely]] {
    return FALSE;
  }
  if (lpFrequency && lpFrequency->QuadPart != 0) {
    CachedQpcFrequency.store(lpFrequency->QuadPart, std::memory_order_relaxed);
  }
  return TRUE;
}

[[gnu::noinline, gnu::cold]]
static void GetSystemInfoSlow(LPSYSTEM_INFO lpSystemInfo) {
  SYSTEM_BASIC_INFORMATION Info;
  if (NtQuerySystemInformation(SystemBasicInformation, &Info, sizeof(Info), nullptr)) {
    return;
  }

  const SYSTEM_INFO LocalInfo {
    .wProcessorArchitecture = PROCESSOR_ARCHITECTURE_ARM64,
    .dwPageSize = Info.PhysicalPageSize,
    .lpMinimumApplicationAddress = reinterpret_cast<void*>(Info.LowestUserAddress),
    .lpMaximumApplicationAddress = reinterpret_cast<void*>(Info.HighestUserAddress),
    .dwActiveProcessorMask = Info.ActiveProcessors,
    .dwNumberOfProcessors = static_cast<BYTE>(Info.NumberOfProcessors),
    .dwProcessorType = 0,
    .dwAllocationGranularity = Info.AllocationGranularity,
    .wProcessorLevel = 0,
    .wProcessorRevision = 0,
  };
  *lpSystemInfo = LocalInfo;

  uint32_t Expected = 0;
  if (CachedSystemInfoState.compare_exchange_strong(Expected, 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    CachedSystemInfo = LocalInfo;
    CachedSystemInfoState.store(2, std::memory_order_release);
  }
}

DLLEXPORT_FUNC(WINBOOL, QueryPerformanceFrequency, (LARGE_INTEGER * lpFrequency)) {
  if (lpFrequency) [[likely]] {
    const int64_t Cached = CachedQpcFrequency.load(std::memory_order_relaxed);
    if (Cached != 0) [[likely]] {
      lpFrequency->QuadPart = Cached;
      return TRUE;
    }
  }
  return QueryPerformanceFrequencySlow(lpFrequency);
}

DLLEXPORT_FUNC(WINBOOL, IsProcessorFeaturePresent, (DWORD ProcessorFeature)) {
  return RtlIsProcessorFeaturePresent(ProcessorFeature);
}

DLLEXPORT_FUNC(void, GetSystemInfo, (LPSYSTEM_INFO lpSystemInfo)) {
  if (CachedSystemInfoState.load(std::memory_order_acquire) == 2) [[likely]] {
    *lpSystemInfo = CachedSystemInfo;
    return;
  }
  GetSystemInfoSlow(lpSystemInfo);
}

DLLEXPORT_FUNC(int, MultiByteToWideChar,
               (UINT CodePage, DWORD dwFlags, LPCCH lpMultiByteStr, int cbMultiByte, LPWSTR lpWideCharStr, int cchWideChar)) {
  uint32_t Size = 0;
  if (!FEXCore::WinRuntime::ValidateMultiByteToWideCharArgs(lpMultiByteStr, cbMultiByte, lpWideCharStr, cchWideChar, Size)) {
    SetLastError(ERROR_INVALID_PARAMETER);
    return 0;
  }

  if (!cchWideChar) {
    if (IsPureAsciiBytes(lpMultiByteStr, Size)) [[likely]] {
      return static_cast<int>(Size);
    }
  } else if (static_cast<uint64_t>(cchWideChar) >= Size) {
    if (TryWidenPureAscii(lpMultiByteStr, Size, lpWideCharStr)) [[likely]] {
      return static_cast<int>(Size);
    }
  } else if (IsPureAsciiBytes(lpMultiByteStr, Size)) {
    SetLastError(ERROR_INSUFFICIENT_BUFFER);
    return 0;
  }

  return MultiByteToWideCharSlow(lpMultiByteStr, Size, lpWideCharStr, cchWideChar);
}

DLLEXPORT_FUNC(int, WideCharToMultiByte,
               (UINT CodePage, DWORD dwFlags, LPCWCH lpWideCharStr, int cchWideChar, LPSTR lpMultiByteStr, int cbMultiByte,
                LPCCH lpDefaultChar, LPBOOL lpUsedDefaultChar)) {
  uint32_t SizeW = 0;
  if (!FEXCore::WinRuntime::ValidateWideCharToMultiByteArgs(lpWideCharStr, cchWideChar, lpMultiByteStr, cbMultiByte, SizeW)) {
    SetLastError(ERROR_INVALID_PARAMETER);
    return 0;
  }

  const uint32_t Chars = SizeW / sizeof(wchar_t);
  if (!cbMultiByte) {
    if (IsPureAsciiWide(lpWideCharStr, Chars)) [[likely]] {
      if (lpUsedDefaultChar) {
        *lpUsedDefaultChar = FALSE;
      }
      return static_cast<int>(Chars);
    }
  } else if (static_cast<uint64_t>(cbMultiByte) >= static_cast<uint64_t>(Chars) * 4) {
    if (TryNarrowPureAscii(lpWideCharStr, Chars, lpMultiByteStr)) [[likely]] {
      if (lpUsedDefaultChar) {
        *lpUsedDefaultChar = FALSE;
      }
      return static_cast<int>(Chars);
    }
  } else if (static_cast<uint32_t>(cbMultiByte) >= Chars) {
    if (IsPureAsciiWide(lpWideCharStr, Chars)) [[likely]] {
      NarrowPureAsciiUnchecked(lpWideCharStr, Chars, lpMultiByteStr);
      if (lpUsedDefaultChar) {
        *lpUsedDefaultChar = FALSE;
      }
      return static_cast<int>(Chars);
    }
  } else if (IsPureAsciiWide(lpWideCharStr, Chars)) {
    SetLastError(ERROR_INSUFFICIENT_BUFFER);
    return 0;
  }

  return WideCharToMultiByteSlow(lpWideCharStr, SizeW, lpMultiByteStr, cbMultiByte, lpUsedDefaultChar);
}

DLLEXPORT_FUNC(DWORD, FormatMessageA,
               (DWORD dwFlags, const void* lpSource, DWORD dwMessageId, DWORD dwLanguageId, LPSTR lpBuffer, DWORD nSize, va_list* Arguments)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(DWORD, FormatMessageW,
               (DWORD dwFlags, const void* lpSource, DWORD dwMessageId, DWORD dwLanguageId, LPWSTR lpBuffer, DWORD nSize, va_list* Arguments)) {
  UNIMPLEMENTED();
}

namespace {
// Keep FEX's internal WinAPI last-error state in a dedicated direct TEB TLS slot
// instead of TEB->LastErrorValue ([x18, #0x68]), which is shared with guest code
// on ARM64EC.
//
// Sentinel states:
// - LAST_ERROR_SLOT_UNINIT: not yet allocated (e.g. before .CRT$FEXH runs).
// - LAST_ERROR_SLOT_UNAVAILABLE: direct slot allocation failed; latched so later
//   error paths never re-acquire PebLock or touch guest TEB->LastErrorValue.
constexpr DWORD LAST_ERROR_SLOT_UNINIT = TLS_OUT_OF_INDEXES;
constexpr DWORD LAST_ERROR_SLOT_UNAVAILABLE = TLS_OUT_OF_INDEXES - 1;
static_assert(!FEXCore::WinRuntime::IsValidTlsSlot(LAST_ERROR_SLOT_UNINIT));
static_assert(!FEXCore::WinRuntime::IsValidTlsSlot(LAST_ERROR_SLOT_UNAVAILABLE));
static_assert(sizeof(void*) >= sizeof(DWORD));

std::atomic<DWORD> LastErrorTlsSlot {LAST_ERROR_SLOT_UNINIT};

// Allocate directly from PEB->TlsBitmap (direct slots 0..63) rather than calling TlsAlloc():
// - avoids recursive SetLastError(ERROR_NO_MORE_ITEMS) if direct slots are exhausted;
// - never uses TLS expansion slots (>= 64), which are torn down before FEX thread cleanup.
[[gnu::noinline]] DWORD AllocLastErrorTlsSlot() {
  RtlAcquirePebLock();
  DWORD Slot = LastErrorTlsSlot.load(std::memory_order_relaxed);
  if (Slot == LAST_ERROR_SLOT_UNINIT) {
    DWORD NewSlot = TLS_OUT_OF_INDEXES;
    auto* Peb = GetCurrentPEB();
    if (Peb && Peb->TlsBitmap) {
      NewSlot = RtlFindClearBitsAndSet(Peb->TlsBitmap, 1, 1);
    }
    if (FEXCore::WinRuntime::IsValidTlsSlot(NewSlot)) {
      GetCurrentTEB()->TlsSlots[NewSlot] = nullptr;
      Slot = NewSlot;
    } else {
      if (NewSlot != TLS_OUT_OF_INDEXES && Peb && Peb->TlsBitmap) {
        RtlClearBits(Peb->TlsBitmap, NewSlot, 1);
      }
      Slot = LAST_ERROR_SLOT_UNAVAILABLE;
    }
    LastErrorTlsSlot.store(Slot, std::memory_order_release);
  }
  RtlReleasePebLock();
  return Slot;
}

void InitLastErrorTlsSlot() {
  if (LastErrorTlsSlot.load(std::memory_order_acquire) == LAST_ERROR_SLOT_UNINIT) {
    (void)AllocLastErrorTlsSlot();
  }
}

__attribute__((used, section(".CRT$FEXH"))) void (*_InitLastErrorTlsSlot)(void) = InitLastErrorTlsSlot;
} // namespace

namespace FEX::Windows {
void SetFEXLastError(ULONG Error) {
  DWORD Slot = LastErrorTlsSlot.load(std::memory_order_acquire);
  if (Slot == LAST_ERROR_SLOT_UNINIT) [[unlikely]] {
    Slot = AllocLastErrorTlsSlot();
  }
  if (FEXCore::WinRuntime::IsValidTlsSlot(Slot)) [[likely]] {
    GetCurrentTEB()->TlsSlots[Slot] = reinterpret_cast<void*>(static_cast<uintptr_t>(Error));
  }
}
} // namespace FEX::Windows

DLLEXPORT_FUNC(DWORD, GetLastError, ()) {
  const DWORD Slot = LastErrorTlsSlot.load(std::memory_order_acquire);
  if (!FEXCore::WinRuntime::IsValidTlsSlot(Slot)) [[unlikely]] {
    return ERROR_SUCCESS;
  }
  return static_cast<DWORD>(reinterpret_cast<uintptr_t>(GetCurrentTEB()->TlsSlots[Slot]));
}

DLLEXPORT_FUNC(void, SetLastError, (DWORD dwErrCode)) {
  FEX::Windows::SetFEXLastError(dwErrCode);
}

DLLEXPORT_FUNC(LONG, RegOpenKeyExA, (HKEY hKey, LPCSTR lpSubKey, DWORD ulOptions, REGSAM samDesired, PHKEY phkResult)) {
  if (hKey != HKEY_LOCAL_MACHINE) {
    UNIMPLEMENTED();
  }

  static constexpr wchar_t RootKeyBuf[] = L"\\Registry\\Machine";
  UNICODE_STRING RootKey {
    .Length = sizeof(RootKeyBuf) - sizeof(wchar_t),
    .MaximumLength = sizeof(RootKeyBuf),
    .Buffer = const_cast<wchar_t*>(RootKeyBuf),
  };
  OBJECT_ATTRIBUTES ObjAttributes;
  InitializeObjectAttributes(&ObjAttributes, &RootKey, OBJ_CASE_INSENSITIVE, nullptr, nullptr);
  HKEY HKLM;
  NTSTATUS Status = NtOpenKeyEx(reinterpret_cast<HANDLE*>(&HKLM), MAXIMUM_ALLOWED, &ObjAttributes, 0);
  if (Status) {
    return RtlNtStatusToDosError(Status);
  }

  StackOrHeapUnicodeString SubKey {lpSubKey};
  InitializeObjectAttributes(&ObjAttributes, &*SubKey, OBJ_CASE_INSENSITIVE, reinterpret_cast<HANDLE>(HKLM), nullptr);
  Status = NtOpenKeyEx(reinterpret_cast<HANDLE*>(phkResult), samDesired, &ObjAttributes, ulOptions);
  NtClose(HKLM);
  return RtlNtStatusToDosError(Status);
}

DLLEXPORT_FUNC(LONG, RegGetValueA, (HKEY hKey, LPCSTR lpSubKey, LPCSTR lpValue, DWORD dwFlags, LPDWORD pdwType, PVOID pvData, LPDWORD pcbData)) {
  if (lpSubKey || dwFlags) {
    UNIMPLEMENTED();
  }
  if (pvData && !pcbData) {
    return ERROR_INVALID_PARAMETER;
  }

  StackOrHeapUnicodeString ValueName {lpValue};

  union {
    KEY_VALUE_PARTIAL_INFORMATION Info;
    uint8_t Buf[512];
  } StackData;
  KEY_VALUE_PARTIAL_INFORMATION* Info = &StackData.Info;
  void* HeapBuf = nullptr;
  ULONG OutSize = 0;

  NTSTATUS Status = NtQueryValueKey(hKey, &*ValueName, KeyValuePartialInformation, Info, sizeof(StackData), &OutSize);
  if ((Status == STATUS_BUFFER_OVERFLOW || Status == STATUS_BUFFER_TOO_SMALL) && OutSize > sizeof(StackData)) {
    HeapBuf = RtlAllocateHeap(GetProcessHeap(), 0, OutSize);
    if (!HeapBuf) {
      return ERROR_NOT_ENOUGH_MEMORY;
    }
    Info = reinterpret_cast<KEY_VALUE_PARTIAL_INFORMATION*>(HeapBuf);
    Status = NtQueryValueKey(hKey, &*ValueName, KeyValuePartialInformation, Info, OutSize, &OutSize);
  }

  auto Cleanup = [&]() {
    if (HeapBuf) {
      RtlFreeHeap(GetProcessHeap(), 0, HeapBuf);
    }
  };

  if (Status) {
    Cleanup();
    return RtlNtStatusToDosError(Status);
  }

  if (pdwType) {
    *pdwType = Info->Type;
  }

  if (pvData) {
    if (*pcbData < Info->DataLength) {
      *pcbData = Info->DataLength;
      Cleanup();
      return ERROR_MORE_DATA;
    }

    memcpy(pvData, Info->Data, Info->DataLength);
  }

  if (pcbData) {
    *pcbData = Info->DataLength;
  }

  Cleanup();
  return ERROR_SUCCESS;
}

DLLEXPORT_FUNC(LONG, RegCloseKey, (HKEY hKey)) {
  return RtlNtStatusToDosError(NtClose(hKey));
}

DLLEXPORT_FUNC(DWORD, GetActiveProcessorCount, (WORD group)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(UINT, GetACP, ()) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, GetLocaleInfoEx, (LPCWSTR lpLocaleName, LCTYPE LCType, LPWSTR lpLCData, int cchData)) {
  UNIMPLEMENTED();
}
