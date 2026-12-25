// On ARM64EC, FEX makes the exits of a block for the code that is at their target, x86 or native. A program can free that code and get
// native code at the same address, for example when a DLL is loaded there.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <windows.h>

using Fn = uint64_t (*)(const char*);
static constexpr SIZE_T Size = 0x10000;
static constexpr SIZE_T FunctionOffset = 0x40;
// Often enough for FEX to translate the caller a second time and to link its exit
static constexpr int Calls = 2000;
static char Text[] = "eleven char";

// The native code of a function of ntdll. x86 code gets a short piece of x86 code from GetProcAddress, which ends with a jump there.
static uint8_t* NativeCode(const char* Name) {
  constexpr uint8_t Start[] = {
    0x48, 0x8b, 0xc4,       // mov rax, rsp
    0x48, 0x89, 0x58, 0x20, // mov [rax + 0x20], rbx
    0x55,                   // push rbp
    0x5d,                   // pop rbp
    0xe9,                   // jmp rel32
  };
  auto* Entry = reinterpret_cast<uint8_t*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), Name));
  REQUIRE(Entry);
  if (memcmp(Entry, Start, sizeof(Start)) != 0) {
    SKIP("ntdll isn't native code");
  }
  int32_t Distance;
  memcpy(&Distance, Entry + sizeof(Start), sizeof(Distance));
  return Entry + sizeof(Start) + sizeof(Distance) + Distance;
}

// Memory for native code. Address can be null.
static uint8_t* AllocateNative(void* Address) {
  // The mingw headers used here only declare VirtualAlloc2 and its parameters for Windows 10 RS4+.
  using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void*, ULONG);
  auto pVirtualAlloc2 = reinterpret_cast<VirtualAlloc2Fn>(GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "VirtualAlloc2"));
  if (!pVirtualAlloc2) {
    return nullptr;
  }
  struct {
    uint64_t Type, Value;
  } Parameter {
    5,    // MemExtendedParameterAttributeFlags
    0x40, // MEM_EXTENDED_PARAMETER_EC_CODE
  };
  return static_cast<uint8_t*>(
    pVirtualAlloc2(GetCurrentProcess(), Address, Size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE, &Parameter, 1));
}

static void Flush(uint8_t* Code) {
  // Proton's x86 FlushInstructionCache returns without calling ntdll, so call it directly.
  using FlushFn = LONG(WINAPI*)(HANDLE, const void*, SIZE_T);
  auto NtFlushInstructionCache = reinterpret_cast<FlushFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtFlushInstructionCache"));
  REQUIRE(NtFlushInstructionCache);
  REQUIRE(NtFlushInstructionCache(GetCurrentProcess(), Code, Size) == 0);
}

static void WriteX86(uint8_t* Function, uint8_t Result) {
  const uint8_t Code[] = {
    0x50,                  // push rax. FEX doesn't make a function that writes to memory a part of its caller.
    0x59,                  // pop rcx
    0xb8, Result, 0, 0, 0, // mov eax, Result
    0xc3,                  // ret
  };
  memcpy(Function, Code, sizeof(Code));
}

// Native code that goes on to another native function
static void WriteNative(uint8_t* Function, const uint8_t* Next) {
  // If this gets translated as x86 code, it returns 2. It never runs as native code, because the entry thunk doesn't use it.
  WriteX86(Function, 2);

  // The distance to the entry thunk is right in front of a native function. x86 code enters the function through this thunk, with the
  // address of the function in x9.
  constexpr int32_t ThunkOffset = 0x20;
  const int32_t Distance = ThunkOffset | 1;
  memcpy(Function - sizeof(Distance), &Distance, sizeof(Distance));

  int32_t NextDistance;
  memcpy(&NextDistance, Next - sizeof(NextDistance), sizeof(NextDistance));
  const struct {
    uint32_t Code[4];
    const uint8_t* Next;
    const uint8_t* NextThunk;
  } Thunk {
    {
      0x58000089, // ldr x9, Next
      0x580000b1, // ldr x17, NextThunk
      0xd61f0220, // br x17
      0xd503201f, // nop
    },
    Next,
    Next + (NextDistance & ~3),
  };
  static_assert(sizeof(Thunk) == 32);
  memcpy(Function + ThunkOffset, &Thunk, sizeof(Thunk));
}

// A function near enough to Target for a `call rel32`, which calls it
static uint8_t* CallTo(const uint8_t* Target) {
  const uintptr_t Base = reinterpret_cast<uintptr_t>(Target) & ~(Size - 1);
  uint8_t* Caller {};
  for (uintptr_t Distance = 2 * Size; !Caller && Distance < 0x7000'0000; Distance += Size) {
    Caller = static_cast<uint8_t*>(VirtualAlloc(reinterpret_cast<void*>(Base - Distance), Size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  }
  REQUIRE(Caller);
  uint8_t Code[] = {
    0x48, 0x83, 0xec, 0x28,    // sub rsp, 0x28
    0xe8, 0,    0,    0,    0, // call Target
    0x48, 0x83, 0xc4, 0x28,    // add rsp, 0x28
    0xc3,                      // ret
  };
  const auto Distance = static_cast<int32_t>(Target - (Caller + 9));
  memcpy(Code + 5, &Distance, sizeof(Distance));
  memcpy(Caller, Code, sizeof(Code));
  DWORD Old;
  REQUIRE(VirtualProtect(Caller, Size, PAGE_EXECUTE_READ, &Old));
  Flush(Caller);
  return Caller;
}

// Returns the first wrong result, or Expected.
static uint64_t CallOften(uint8_t* Caller, uint64_t Expected) {
  for (int i = 0; i < Calls; ++i) {
    if (const auto Result = reinterpret_cast<Fn>(Caller)(Text); Result != Expected) {
      return Result;
    }
  }
  return Expected;
}

TEST_CASE("A call to x86 code that is replaced by native code, and by x86 code again") {
  const auto* Strlen = NativeCode("strlen");
  auto* Probe = AllocateNative(nullptr);
  if (!Probe) {
    SKIP("no memory for native code");
  }
  VirtualFree(Probe, 0, MEM_RELEASE);

  // Another allocation, of FEX for example, can take the address while it's free. Then try it with another one.
  for (int i = 0; i < 16; ++i) {
    auto* Memory = static_cast<uint8_t*>(VirtualAlloc(nullptr, Size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
    REQUIRE(Memory);
    auto* Function = Memory + FunctionOffset;
    WriteX86(Function, 1);
    auto* Caller = CallTo(Function);
    REQUIRE(CallOften(Caller, 1) == 1);

    REQUIRE(VirtualFree(Memory, 0, MEM_RELEASE));
    if (AllocateNative(Memory) != Memory) {
      continue;
    }
    WriteNative(Function, Strlen);
    Flush(Memory);
    REQUIRE(CallOften(Caller, 11) == 11);

    REQUIRE(VirtualFree(Memory, 0, MEM_RELEASE));
    if (VirtualAlloc(Memory, Size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) != Memory) {
      continue;
    }
    WriteX86(Function, 3);
    CHECK(CallOften(Caller, 3) == 3);
    return;
  }
  FAIL("the address was never free");
}
