// The stack of the main thread can use as much as RLIMIT_STACK allows, also if the program raises the limit itself. GCC does that.
// FEX has room for 128 MB. The stack has to end there, also with a higher limit.

#include <catch2/catch_test_macros.hpp>

#include <alloca.h>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#ifndef SYS_mseal
#define SYS_mseal 462
#endif

constexpr size_t MB = 1024 * 1024;

static bool IsFEX() {
  uint32_t EAX = 0x4000'0000, EBX, ECX = 0, EDX;
  asm volatile("cpuid" : "+a"(EAX), "=b"(EBX), "+c"(ECX), "=d"(EDX));
  return EBX == 0x4958'4546; // "FEXI"
}

static bool SetLimit(rlim_t Limit) {
  struct rlimit Value {};
  if (getrlimit(RLIMIT_STACK, &Value) != 0 || (Value.rlim_max != RLIM_INFINITY && Value.rlim_max < Limit)) {
    return false;
  }
  Value.rlim_cur = Limit;
  return setrlimit(RLIMIT_STACK, &Value) == 0;
}

// The C library uses prlimit64 for setrlimit
static bool SetLimitOldSyscall(rlim_t Limit) {
  struct {
    unsigned long Current, Max;
  } Value {static_cast<unsigned long>(Limit), static_cast<unsigned long>(Limit)};
  return syscall(SYS_setrlimit, RLIMIT_STACK, &Value) == 0;
}

// From the top down, like a program that calls more and more functions
__attribute__((noinline)) static void UseStack(size_t Size) {
  auto Memory = static_cast<volatile char*>(alloca(Size));
  for (size_t Offset = Size; Offset >= 4096; Offset -= 4096) {
    Memory[Offset - 4096] = 1;
  }
}

// Runs code that is this far down on the stack
__attribute__((noinline)) static bool RunCodeOnStack(size_t Down) {
  constexpr unsigned char Code[] = {0xb8, 42, 0, 0, 0, 0xc3}; // mov eax, 42; ret
  auto Memory = static_cast<unsigned char*>(alloca(Down));
  memcpy(Memory, Code, sizeof(Code));
  __builtin___clear_cache(reinterpret_cast<char*>(Memory), reinterpret_cast<char*>(Memory) + sizeof(Code));
  return reinterpret_cast<int (*)()>(Memory)() == 42;
}

static uintptr_t PageOnStack() {
  return reinterpret_cast<uintptr_t>(__builtin_frame_address(0)) & ~(static_cast<uintptr_t>(sysconf(_SC_PAGESIZE)) - 1);
}

// Like glibc, when dlopen loads a library that needs an executable stack
static bool MakeStackExecutable() {
  return mprotect(reinterpret_cast<void*>(PageOnStack()), sysconf(_SC_PAGESIZE), PROT_READ | PROT_WRITE | PROT_EXEC | PROT_GROWSDOWN) == 0;
}

struct KernelMapping {
  size_t Size {};
  std::string Permissions;
};

static KernelMapping FindKernelMapping(uintptr_t Address) {
  FILE* Maps = fopen("/proc/self/maps", "r");
  if (!Maps) {
    return {};
  }
  char Line[512];
  KernelMapping Result;
  while (fgets(Line, sizeof(Line), Maps)) {
    unsigned long long Begin, End;
    char Permissions[5] {};
    if (sscanf(Line, "%llx-%llx %4s", &Begin, &End, Permissions) == 3 && Begin <= Address && Address < End) {
      Result = {static_cast<size_t>(End - Begin), Permissions};
    }
  }
  fclose(Maps);
  return Result;
}

// The size of the kernel's mapping that has this function's stack frame
static size_t StackMappingSize() {
  return FindKernelMapping(reinterpret_cast<uintptr_t>(__builtin_frame_address(0))).Size;
}

// The kernel can't write to memory without PROT_WRITE.
static bool IsWritable(void* Address) {
  int Pipe[2];
  if (pipe(Pipe) != 0 || write(Pipe[1], "x", 1) != 1) {
    return true;
  }
  return read(Pipe[0], Address, 1) == 1;
}

// Runs Fn in the main thread of a child process, and returns the status of wait.
template<typename F>
static int InChild(F&& Fn) {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    const struct rlimit NoCore {};
    setrlimit(RLIMIT_CORE, &NoCore);
    signal(SIGSEGV, SIG_DFL);
    _exit(Fn());
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return Status;
}

// Sets the limit and starts one of the programs below.
static int Start(rlim_t Limit, const char* Program) {
  return InChild([=] {
    if (SetLimit(Limit)) {
      execl("/proc/self/exe", "main_stack_limit", Program, nullptr);
    }
    return 127;
  });
}

static int Use(bool (*Set)(rlim_t), rlim_t Limit, size_t Size) {
  return InChild([=] {
    if (!Set(Limit)) {
      return 127;
    }
    UseStack(Size);
    return 0;
  });
}

// Makes the stack executable when 32 MB of it are in use and the page 20 MB down is sealed, so that the kernel refuses to change that page.
// 0: the stack above the page is executable, and the page is as before. 77: no mseal
static int MakeExecutableAboveSealedPage() {
  UseStack(32 * MB);
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  const uintptr_t Page = PageOnStack() - 20 * MB;
  if (syscall(SYS_mseal, Page, PageSize, 0) != 0) {
    return 77;
  }
  if (!MakeStackExecutable()) {
    return 1;
  }
  if (FindKernelMapping(Page).Permissions != "rw-p") {
    return 2;
  }
  // 4 MB down is in the first 8 MB, 12 MB down is in what the higher limit has added.
  return RunCodeOnStack(4 * MB) && RunCodeOnStack(12 * MB) ? 0 : 3;
}

static void CheckSegfault(int Status) {
  CHECK(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGSEGV);
}

static bool CanRaise(rlim_t Limit = 64 * MB) {
  struct rlimit Value {};
  return getrlimit(RLIMIT_STACK, &Value) == 0 && Value.rlim_cur <= 8 * MB && (Value.rlim_max == RLIM_INFINITY || Value.rlim_max >= Limit);
}

// The programs that the tests start
TEST_CASE("Main stack: use 32 MB", "[.use32]") {
  UseStack(32 * MB);
}

TEST_CASE("Main stack: use 100 MB", "[.use100]") {
  UseStack(100 * MB);
}

TEST_CASE("Main stack: use 160 MB", "[.use160]") {
  UseStack(160 * MB);
}

TEST_CASE("Main stack: raise the limit, then make the stack executable", "[.executable]") {
  REQUIRE(SetLimit(64 * MB));
  UseStack(32 * MB);
  CHECK(StackMappingSize() >= 32 * MB);
  REQUIRE(MakeStackExecutable());
  CHECK(StackMappingSize() >= 32 * MB);
  CHECK(RunCodeOnStack(20 * MB));
}

TEST_CASE("Main stack: make the stack executable above a sealed page", "[.sealed]") {
  _exit(SetLimit(64 * MB) ? MakeExecutableAboveSealedPage() : 127);
}

TEST_CASE("Main stack: limit from before the start") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  CHECK(Start(64 * MB, "[use32]") == 0);
  CheckSegfault(Start(16 * MB, "[use32]"));
}

TEST_CASE("Main stack: limit raised by the program") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  CHECK(Use(SetLimit, 64 * MB, 32 * MB) == 0);
  CHECK(Use(SetLimitOldSyscall, 64 * MB, 32 * MB) == 0);

  // The limit still counts.
  CheckSegfault(Use(SetLimit, 16 * MB, 32 * MB));

  // More than once
  CHECK(InChild([] {
          for (const size_t Size : {16, 32, 64}) {
            if (!SetLimit(Size * MB)) {
              return 127;
            }
            UseStack((Size - 4) * MB);
          }
          return 0;
        }) == 0);
}

TEST_CASE("Main stack: limit raised by another thread with its own ID") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  CHECK(InChild([] {
          bool Set = false;
          std::thread([&Set] {
            struct {
              uint64_t Current, Max;
            } Value {64 * MB, 64 * MB};
            Set = syscall(SYS_prlimit64, syscall(SYS_gettid), RLIMIT_STACK, &Value, nullptr) == 0;
          }).join();
          if (!Set) {
            return 127;
          }
          UseStack(32 * MB);
          return 0;
        }) == 0);
}

TEST_CASE("Main stack: ends after 128 MB") {
  if (!CanRaise(RLIM_INFINITY)) {
    SKIP("The limit for the stack is too high, or it can't be removed");
  }

  for (const rlim_t Limit : {rlim_t {128 * MB}, rlim_t {256 * MB}, rlim_t {RLIM_INFINITY}}) {
    CAPTURE(Limit);
    CHECK(Start(Limit, "[use100]") == 0);
    CHECK(Use(SetLimit, Limit, 100 * MB) == 0);

    // Linux without FEX has more room for the stack.
    if (Limit == 128 * MB || IsFEX()) {
      CheckSegfault(Start(Limit, "[use160]"));
      CheckSegfault(Use(SetLimit, Limit, 160 * MB));
    }
  }
}

TEST_CASE("Main stack: executable after the limit was raised") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  CHECK(Start(8 * MB, "[executable]") == 0);

  // The kernel doesn't merge the stack's mappings in a forked process.
  CHECK(InChild([] {
          if (!SetLimit(64 * MB)) {
            return 127;
          }
          UseStack(32 * MB);
          return MakeStackExecutable() && RunCodeOnStack(20 * MB) ? 0 : 1;
        }) == 0);
}

TEST_CASE("Main stack: PROT_GROWSDOWN stops at another mapping") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  for (const int Type : {MAP_PRIVATE, MAP_SHARED}) {
    for (const size_t Down : {4 * MB, 20 * MB}) {
      CAPTURE(Type, Down);
      // Maps a page that isn't part of the stack, with the same protection
      const auto Run = [=](bool RunPage) {
        return InChild([=] {
          if (!SetLimit(64 * MB)) {
            return 127;
          }
          UseStack(32 * MB);
          const size_t PageSize = sysconf(_SC_PAGESIZE);
          const uintptr_t Page = PageOnStack() - Down;
          auto Memory = reinterpret_cast<unsigned char*>(Page);
          if (mmap(Memory, PageSize, PROT_READ | PROT_WRITE, Type | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != Memory) {
            return 1;
          }
          Memory[0] = 0xc3; // ret
          if (!MakeStackExecutable() || !RunCodeOnStack(Down - 1 * MB)) {
            return 2;
          }
          if (RunPage) {
            reinterpret_cast<void (*)()>(Memory)();
            return 3;
          }
          // Neither the page nor the stack below it has changed.
          for (const uintptr_t Address : {Page, Page - PageSize, Page - 4 * MB}) {
            const auto Permissions = FindKernelMapping(Address).Permissions;
            if (Permissions.compare(0, 3, "rw-") != 0) {
              return 4;
            }
          }
          return 0;
        });
      };
      CHECK(Run(false) == 0);
      CheckSegfault(Run(true));
    }
  }
}

TEST_CASE("Main stack: PROT_GROWSDOWN changes the stack above a sealed page") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  // One mapping of the kernel, and more than one in a forked process
  const int Started = Start(8 * MB, "[sealed]");
  const int Forked = InChild([] { return SetLimit(64 * MB) ? MakeExecutableAboveSealedPage() : 127; });
  if (WIFEXITED(Started) && WEXITSTATUS(Started) == 77) {
    SKIP("The kernel has no mseal");
  }
  CHECK(Started == 0);
  CHECK(Forked == 0);
}

TEST_CASE("Main stack: other mappings below it stay") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  CHECK(InChild([] {
          const size_t PageSize = sysconf(_SC_PAGESIZE);
          auto Page = reinterpret_cast<char*>(PageOnStack() - 32 * MB);
          if (mmap(Page, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != Page) {
            return 1;
          }
          if (!SetLimit(64 * MB)) {
            return 127;
          }
          // The part above it is still for the stack
          UseStack(24 * MB);
          return IsWritable(Page) ? 2 : 0;
        }) == 0);
}

TEST_CASE("Main stack: a page that the program has protected stays") {
  if (!CanRaise(100 * MB)) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }
  if (!IsFEX()) {
    SKIP("Without FEX nothing is mapped below the stack");
  }

  CHECK(InChild([] {
          const size_t PageSize = sysconf(_SC_PAGESIZE);
          auto Page = reinterpret_cast<char*>(PageOnStack() - 32 * MB);
          if (mprotect(Page, PageSize, PROT_READ | PROT_WRITE) != 0 || mprotect(Page, PageSize, PROT_NONE) != 0) {
            return 1;
          }
          // The first change makes everything above the page usable, the second one stops there.
          if (!SetLimit(64 * MB) || !SetLimit(100 * MB)) {
            return 127;
          }
          UseStack(24 * MB);
          return IsWritable(Page) ? 2 : 0;
        }) == 0);
}
