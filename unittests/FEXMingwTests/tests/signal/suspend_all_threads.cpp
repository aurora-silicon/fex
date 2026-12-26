// SPDX-License-Identifier: MIT
// A program can suspend all other threads that it finds in its process, for example to write a dump. Some of them are FEX's own, and hold
// locks from time to time. The program has to be able to go on meanwhile, also if it gets to new code.

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>
#include <windows.h>
#include <tlhelp32.h>

namespace {
// With __fastcall, the argument is in ECX for 32-bit programs as well.
using Function = uint32_t(__fastcall*)(uint32_t);

constexpr uint32_t NumFunctions = 60000;
constexpr uint32_t Milliseconds = 3000;

// The exit codes of the child
constexpr DWORD Good = 42, NoOtherThreads = 43;

// uint32_t Add(uint32_t Arg) { return Index + Arg; }
// None of the constants has more than 16 bits. In 32-bit code, FEX's disk cache takes larger ones for addresses, and it only stores some of
// the functions that are the same but for these.
std::array<uint8_t, 16> MakeAdd(uint32_t Index) {
  const auto Byte = [Index](uint32_t Number) {
    return static_cast<uint8_t>(Index >> (Number * 8));
  };
  return {
    0xb8, Byte(2), Byte(3), 0, 0, // mov eax, Index >> 16
    0xc1, 0xe0,    16,            // shl eax, 16
    0x05, Byte(0), Byte(1), 0, 0, // add eax, Index & 0xffff
    0x01, 0xc8,                   // add eax, ecx
    0xc3,                         // ret
  };
}

std::vector<HANDLE> OpenOtherThreads() {
  std::vector<HANDLE> Threads;
  const auto Snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  REQUIRE(Snapshot != INVALID_HANDLE_VALUE);
  THREADENTRY32 Entry {};
  Entry.dwSize = sizeof(Entry);
  for (BOOL Found = Thread32First(Snapshot, &Entry); Found; Found = Thread32Next(Snapshot, &Entry)) {
    if (Entry.th32OwnerProcessID == GetCurrentProcessId() && Entry.th32ThreadID != GetCurrentThreadId()) {
      const auto Thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, Entry.th32ThreadID);
      REQUIRE(Thread);
      Threads.push_back(Thread);
    }
  }
  CloseHandle(Snapshot);
  return Threads;
}
} // namespace

// The test after this one runs it, in a process of its own.
TEST_CASE("Child that suspends all other threads and gets to new code", "[.]") {
  using Code = decltype(MakeAdd(0));
  const auto Codes = static_cast<Code*>(VirtualAlloc(nullptr, NumFunctions * sizeof(Code), MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
  REQUIRE(Codes);
  for (uint32_t i = 0; i < NumFunctions; ++i) {
    Codes[i] = MakeAdd(i);
  }
  uint32_t Next {}, Wrong {}, Failed {};
  const auto RunNewCode = [&] {
    const auto Add = reinterpret_cast<Function>(reinterpret_cast<uintptr_t>(&Codes[Next]));
    Wrong += Add(1) != Next + 1;
    ++Next;
  };

  const auto Threads = OpenOtherThreads();
  uint32_t Random {1};
  const auto Begin = GetTickCount64();
  while (Next + 3 <= NumFunctions && GetTickCount64() - Begin < Milliseconds) {
    // Work for FEX's threads, and then stop them at any point of it
    RunNewCode();
    RunNewCode();
    Random = Random * 1103515245 + 12345;
    for (uint32_t i = Random >> 20; i; --i) {
      YieldProcessor();
    }
    for (const auto Thread : Threads) {
      Failed += SuspendThread(Thread) == static_cast<DWORD>(-1);
    }
    for (const auto Thread : Threads) {
      // This is how programs wait until the thread has really stopped. A thread of FEX may have no context for a 32-bit program.
      CONTEXT Context {};
      Context.ContextFlags = CONTEXT_CONTROL;
      GetThreadContext(Thread, &Context);
    }
    RunNewCode();
    for (const auto Thread : Threads) {
      Failed += ResumeThread(Thread) == static_cast<DWORD>(-1);
    }
  }
  // ExitProcess would also test how FEX's threads end.
  TerminateProcess(GetCurrentProcess(), Wrong || Failed ? 1 : Threads.empty() ? NoOtherThreads : Good);
}

TEST_CASE("A program suspends all other threads and gets to new code") {
  wchar_t Path[MAX_PATH];
  const auto Length = GetModuleFileNameW(nullptr, Path, MAX_PATH);
  REQUIRE(Length > 0);
  REQUIRE(Length < MAX_PATH);

  // With the disk cache, FEX has a thread that stores all new code. The cache is empty at first, or there would be nothing to store.
  const auto Cache = std::filesystem::temp_directory_path() / (L"fex-suspend-" + std::to_wstring(GetCurrentProcessId()));
  REQUIRE(SetEnvironmentVariableW(L"FEX_DISKCACHE", L"1"));
  REQUIRE(SetEnvironmentVariableW(L"FEX_DISKCACHEPATH", Cache.c_str()));

  // CreateProcess may write to this.
  std::wstring Command = L"\"" + std::wstring {Path} + L"\" \"Child that suspends all other threads and gets to new code\"";
  STARTUPINFOW Startup {};
  Startup.cb = sizeof(Startup);
  PROCESS_INFORMATION Process {};
  REQUIRE(CreateProcessW(Path, Command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &Startup, &Process));
  const bool Ended = WaitForSingleObject(Process.hProcess, 20000) == WAIT_OBJECT_0;
  DWORD ExitCode {};
  GetExitCodeProcess(Process.hProcess, &ExitCode);
  if (!Ended) {
    TerminateProcess(Process.hProcess, 1);
    WaitForSingleObject(Process.hProcess, 5000);
  }
  CloseHandle(Process.hThread);
  CloseHandle(Process.hProcess);
  std::error_code Error;
  std::filesystem::remove_all(Cache, Error);

  // If not, it waits for a thread that it has suspended itself.
  REQUIRE(Ended);
  if (ExitCode == NoOtherThreads) {
    WARN("FEX has no threads of its own here, so there was nothing to suspend.");
  } else {
    CHECK(ExitCode == Good);
  }
}
