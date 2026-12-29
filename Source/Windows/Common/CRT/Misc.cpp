// SPDX-License-Identifier: MIT
#define _SECIMP
#define _CRTIMP
#include <cstdlib>
#include <cstdint>
#include <unistd.h>
#include <wchar.h>
#include <windef.h>
#include <winternl.h>
#include <winbase.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include "../Priv.h"

namespace {
struct EnvHashSlot {
  const char* Name;
  const char* Value;
  uint32_t NameLen;
  uint32_t Hash;
};

char* Env;
char** EnvArray;
EnvHashSlot* EnvHashTable;
size_t EnvHashMask;

constexpr uint32_t HashEnvNameLower(const char* Name, size_t Len) noexcept {
  uint32_t H = 2166136261U;
  for (size_t i = 0; i < Len; ++i) {
    H ^= FEXCore::WinRuntime::AsciiToLower(static_cast<unsigned char>(Name[i]));
    H *= 16777619U;
  }
  return H;
}

void InitEnv() {
  RtlAcquirePebLock();
  auto* Peb = NtCurrentTeb()->ProcessEnvironmentBlock;
  auto* ProcessParams = Peb ? reinterpret_cast<RTL_USER_PROCESS_PARAMETERS64*>(Peb->ProcessParameters) : nullptr;
  const wchar_t* EnvW = ProcessParams ? reinterpret_cast<const wchar_t*>(ProcessParams->Environment) : nullptr;

  uint32_t SizeW = 0;
  DWORD Size = 0;
  if (FEXCore::WinRuntime::MeasureUtf16EnvironmentBytes(EnvW, SizeW) && SizeW > 0) {
    if (!NT_SUCCESS(RtlUnicodeToMultiByteSize(&Size, const_cast<wchar_t*>(EnvW), SizeW))) {
      Size = 0;
    }
  }

  // Always allocate at least 2 NUL bytes so Env is safely double-NUL terminated.
  Env = reinterpret_cast<char*>(RtlAllocateHeap(GetProcessHeap(), 0, static_cast<size_t>(Size) + 2));
  if (Env) {
    ULONG Written = 0;
    if (Size > 0 && NT_SUCCESS(RtlUnicodeToMultiByteN(Env, Size, &Written, EnvW, SizeW))) {
      Env[Written] = '\0';
      Env[Written + 1] = '\0';
    } else {
      Env[0] = '\0';
      Env[1] = '\0';
    }
  }

  size_t EnvCount = 0;
  if (Env) {
    char* It = Env;
    while (*It) {
      EnvCount++;
      It += strlen(It) + 1;
    }
  }

  // Build an immutable power-of-2 open-addressed hash table so getenv() runs in O(1)
  // while preserving first-match ASCII case-insensitive LookupEnvValue semantics.
  size_t TableCap = 16;
  while (TableCap < EnvCount * 2 && TableCap < (size_t {1} << 20)) {
    TableCap <<= 1;
  }
  if (Env && EnvCount > 0 && TableCap > EnvCount) {
    EnvHashTable = reinterpret_cast<EnvHashSlot*>(RtlAllocateHeap(GetProcessHeap(), HEAP_ZERO_MEMORY, TableCap * sizeof(EnvHashSlot)));
    if (EnvHashTable) {
      EnvHashMask = TableCap - 1;
    }
  }

  EnvArray = reinterpret_cast<char**>(RtlAllocateHeap(GetProcessHeap(), 0, (EnvCount + 1) * sizeof(char*)));
  if (Env) {
    char* It = Env;
    for (size_t i = 0; i < EnvCount; i++) {
      if (EnvArray) {
        EnvArray[i] = It;
      }
      const char* Eq = nullptr;
      char* Cur = It;
      while (*Cur != '\0') {
        if (!Eq && *Cur == '=') {
          Eq = Cur;
        }
        ++Cur;
      }
      if (EnvHashTable && Eq && Eq != It) {
        const size_t NameLen = static_cast<size_t>(Eq - It);
        if (NameLen <= std::numeric_limits<uint32_t>::max()) {
          const uint32_t Hash = HashEnvNameLower(It, NameLen);
          size_t Idx = Hash & EnvHashMask;
          while (true) {
            EnvHashSlot& Slot = EnvHashTable[Idx];
            if (!Slot.Name) {
              Slot = EnvHashSlot {
                .Name = It,
                .Value = Eq + 1,
                .NameLen = static_cast<uint32_t>(NameLen),
                .Hash = Hash,
              };
              break;
            }
            if (Slot.Hash == Hash && Slot.NameLen == NameLen && FEXCore::WinRuntime::AsciiIEqualsN(Slot.Name, It, NameLen)) {
              // First matching entry wins, matching LookupEnvValue.
              break;
            }
            Idx = (Idx + 1) & EnvHashMask;
          }
        }
      }
      It = Cur + 1;
    }
  }
  if (EnvArray) {
    EnvArray[EnvCount] = nullptr;
  }

  RtlReleasePebLock();
}

__attribute__((used, section(".CRT$FEXB"))) void (*_InitEnv)(void) = InitEnv;
} // namespace

DLLEXPORT_FUNC(char***, __p__environ, ()) {
  return &EnvArray;
}

char* getenv(const char* VarName) {
  if (!VarName || VarName[0] == '\0') {
    return nullptr;
  }
  if (!EnvHashTable) [[unlikely]] {
    return const_cast<char*>(FEXCore::WinRuntime::LookupEnvValue(Env, VarName));
  }
  uint32_t Hash = 2166136261U;
  size_t Len = 0;
  for (const char* P = VarName; *P != '\0'; ++P, ++Len) {
    Hash ^= FEXCore::WinRuntime::AsciiToLower(static_cast<unsigned char>(*P));
    Hash *= 16777619U;
  }
  size_t Idx = Hash & EnvHashMask;
  while (true) {
    const EnvHashSlot& Slot = EnvHashTable[Idx];
    if (!Slot.Name) {
      return nullptr;
    }
    if (Slot.Hash == Hash && Slot.NameLen == Len && FEXCore::WinRuntime::AsciiIEqualsN(Slot.Name, VarName, Len)) {
      return const_cast<char*>(Slot.Value);
    }
    Idx = (Idx + 1) & EnvHashMask;
  }
}

int atexit(void (*)(void)) {
  return 0;
}

#pragma push_macro("abort")
#undef abort
void abort(void) {
  UNIMPLEMENTED();
}
#pragma pop_macro("abort")

int getpid(void) {
  return static_cast<int>(GetCurrentProcessId());
}

void exit(int _Code) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(void, _assert, (const char* message, const char* file, unsigned line)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(
  uintptr_t, _beginthreadex,
  (void* security, unsigned stack_size, unsigned(__stdcall* start_address)(void*), void* arglist, unsigned initflag, unsigned* thrdaddr)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int*, __sys_nerr, (void)) {
  UNIMPLEMENTED();
}
