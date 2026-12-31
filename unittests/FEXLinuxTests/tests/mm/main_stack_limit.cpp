// The stack of the main thread can use as much as RLIMIT_STACK allows, also if the program raises the limit itself. GCC does that.

#include <catch2/catch_test_macros.hpp>

#include <alloca.h>
#include <csignal>
#include <cstdint>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

constexpr size_t MB = 1024 * 1024;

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

static bool CanRaise() {
  struct rlimit Value {};
  return getrlimit(RLIMIT_STACK, &Value) == 0 && Value.rlim_cur <= 8 * MB && (Value.rlim_max == RLIM_INFINITY || Value.rlim_max >= 64 * MB);
}

// The program that the test starts
TEST_CASE("Main stack: use 32 MB", "[.child]") {
  UseStack(32 * MB);
}

TEST_CASE("Main stack: limit from before the start") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  auto Start = [](rlim_t Limit) {
    return InChild([=] {
      if (SetLimit(Limit)) {
        execl("/proc/self/exe", "main_stack_limit", "[.child]", nullptr);
      }
      return 127;
    });
  };
  CHECK(Start(64 * MB) == 0);
  CHECK(Start(16 * MB) != 0);
}

TEST_CASE("Main stack: limit raised by the program") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  auto Use = [](auto Set, rlim_t Limit, size_t Size) {
    return InChild([=] {
      if (!Set(Limit)) {
        return 127;
      }
      UseStack(Size);
      return 0;
    });
  };

  CHECK(Use(SetLimit, 64 * MB, 32 * MB) == 0);
  CHECK(Use(SetLimitOldSyscall, 64 * MB, 32 * MB) == 0);

  // The limit still counts.
  const int Status = Use(SetLimit, 16 * MB, 32 * MB);
  CHECK(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGSEGV);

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

TEST_CASE("Main stack: other mappings below it stay") {
  if (!CanRaise()) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  const int Status = InChild([] {
    const uintptr_t Here = reinterpret_cast<uintptr_t>(__builtin_frame_address(0)) & ~uintptr_t {4095};
    auto Page = reinterpret_cast<char*>(Here - 32 * MB);
    if (mmap(Page, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != Page) {
      return 1;
    }
    if (!SetLimit(64 * MB)) {
      return 127;
    }
    // The part above it is still for the stack
    UseStack(24 * MB);

    // The kernel can't write there.
    int Pipe[2];
    if (pipe(Pipe) != 0 || write(Pipe[1], "x", 1) != 1) {
      return 2;
    }
    return read(Pipe[0], Page, 1) == -1 ? 0 : 3;
  });
  CHECK(Status == 0);
}
