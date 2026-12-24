// Where signal frames go: their alignment, what they leave alone, and alternate stacks that are too short for another one.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef AT_MINSIGSTKSZ
#define AT_MINSIGSTKSZ 51
#endif
#ifndef SS_AUTODISARM
#define SS_AUTODISARM (1U << 31)
#endif

namespace {
constexpr size_t StackSize = 64 * 1024;
constexpr uint8_t Pattern = 0xEE;

volatile uintptr_t EntryStack;
volatile uintptr_t FXSave;
volatile int Entered;
volatile int Returned;
// The signals that the handlers for SIGUSR1 raise
volatile int NestedSignal;
volatile int NestedCount;

void SendToSelf(int Signal) {
  ::syscall(SYS_tgkill, getpid(), ::syscall(SYS_gettid), Signal);
}

void OnSignal(int) {
  // The function starts with a push of the frame pointer.
  EntryStack = reinterpret_cast<uintptr_t>(__builtin_frame_address(0)) + sizeof(void*);
  Entered = Entered + 1;
}

void OnSignalInfo(int Signal, siginfo_t*, void* Context) {
  OnSignal(Signal);
  EntryStack = reinterpret_cast<uintptr_t>(__builtin_frame_address(0)) + sizeof(void*);
  FXSave = reinterpret_cast<uintptr_t>(static_cast<ucontext_t*>(Context)->uc_mcontext.fpregs);
#ifndef __x86_64__
  // The state in the older FSAVE format comes first.
  FXSave = FXSave + 112;
#endif
}

void OnSignalNested(int) {
  // So that the next frame is clearly below this one
  volatile uint8_t Space[512];
  Space[0] = 0;
  Entered = Entered + 1;
  if (NestedCount > 0) {
    NestedCount = NestedCount - 1;
    SendToSelf(NestedSignal);
  }
  Returned = Returned + 1 + Space[0];
}

// The flags of the alternate stack while OnSignalAskStack runs
volatile int StackFlags;

void OnSignalAskStack(int) {
  stack_t Current {};
  sigaltstack(nullptr, &Current);
  StackFlags = Current.ss_flags;
  SendToSelf(SIGUSR2);
}

void SetHandler(int Signal, void (*Handler)(int), int Flags) {
  struct sigaction Action {};
  Action.sa_handler = Handler;
  Action.sa_flags = Flags;
  sigaction(Signal, &Action, nullptr);
}

int SetAltStack(uint8_t* Begin, size_t Size, int Flags = 0) {
  stack_t Stack {};
  Stack.ss_sp = Begin;
  Stack.ss_size = Size;
  Stack.ss_flags = Flags;
  return sigaltstack(&Stack, nullptr);
}

// Shared, so that the test sees what a child has written
uint8_t* MapStack() {
  void* Stack = mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Stack != MAP_FAILED);
  memset(Stack, Pattern, StackSize);
  return static_cast<uint8_t*>(Stack);
}

bool IsUnchanged(const uint8_t* Begin, const uint8_t* End) {
  return std::all_of(Begin, End, [](uint8_t Byte) { return Byte == Pattern; });
}

// Sends SIGUSR1 to this thread while the stack pointer has the given value
void SendOnStack(uint8_t* Stack) {
#ifdef __x86_64__
  long Result = SYS_tgkill;
  __asm volatile(R"(
    mov rbx, rsp
    mov rsp, %[Stack]
    syscall
    mov rsp, rbx
  )"
                 : "+a"(Result)
                 : [Stack] "r"(Stack), "D"(static_cast<long>(getpid())), "S"(::syscall(SYS_gettid)), "d"(static_cast<long>(SIGUSR1))
                 : "rbx", "rcx", "r11", "cc", "memory");
#else
  int Result = SYS_tgkill;
  __asm volatile(R"(
    mov edi, esp
    mov esp, esi
    int 0x80
    mov esp, edi
  )"
                 : "+a"(Result)
                 : "S"(Stack), "b"(getpid()), "c"(static_cast<int>(::syscall(SYS_gettid))), "d"(SIGUSR1)
                 : "edi", "cc", "memory");
#endif
}

// The test only sees how the child ended, so the child says itself which condition was false
#define CHECK_IN_CHILD(Condition) CheckInChild(Condition, #Condition)
bool CheckInChild(bool Value, const char* Condition) {
  if (!Value) {
    dprintf(STDERR_FILENO, "In the child: %s is false\n", Condition);
  }
  return Value;
}

// Returns the wait status: zero if the case returned true
template<typename F>
int RunInChild(F Case) {
  const pid_t Child = fork();
  if (Child == 0) {
    const rlimit NoCore {};
    setrlimit(RLIMIT_CORE, &NoCore);
    // Catch2 has a handler
    signal(SIGSEGV, SIG_DFL);
    alarm(10);
    // With lazy binding, the first call of a function looks up its symbol. That needs more than what is left of the short stacks here, so
    // do it before a handler calls them. Signal 0 only checks if the thread is there.
    SendToSelf(0);
    _exit(Case() ? 0 : 1);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return Status;
}

bool EndedBySegfault(int Status) {
  return WIFSIGNALED(Status) && WTERMSIG(Status) == SIGSEGV;
}

// How much of an alternate stack a signal uses before its handler starts. This depends on the CPU's features.
size_t GetFrameSize(int InfoFlag) {
  uint8_t* Shared = MapStack();
  const int Status = RunInChild([&] {
    uint8_t* Stack = MapStack();
    SetAltStack(Stack, StackSize);
    SetHandler(SIGUSR1, OnSignal, SA_ONSTACK | InfoFlag);
    raise(SIGUSR1);
    const size_t Size = reinterpret_cast<uintptr_t>(Stack) + StackSize - EntryStack;
    memcpy(Shared, &Size, sizeof(Size));
    return Entered == 1;
  });
  REQUIRE(Status == 0);
  size_t Size {};
  memcpy(&Size, Shared, sizeof(Size));
  munmap(Shared, StackSize);
  return Size;
}
} // namespace

TEST_CASE("signal frame: alignment and what is above it") {
  for (bool AltStack : {false, true}) {
    for (bool Info : {false, true}) {
      CAPTURE(AltStack, Info);
      const int Status = RunInChild([&] {
        uint8_t* Stack = MapStack();
        uint8_t* OtherStack = MapStack();
        struct sigaction Action {};
        Action.sa_flags = AltStack ? SA_ONSTACK : 0;
        if (Info) {
          Action.sa_flags |= SA_SIGINFO;
          Action.sa_sigaction = OnSignalInfo;
        } else {
          Action.sa_handler = OnSignal;
        }
        sigaction(SIGUSR1, &Action, nullptr);

        for (int Shift = 0; Shift < 64; ++Shift) {
          memset(Stack, Pattern, StackSize);
          uint8_t* End = Stack + StackSize - 1024 - Shift;
          Entered = 0;
          if (AltStack) {
            SetAltStack(Stack, End - Stack);
            SendOnStack(OtherStack + StackSize - 1024);
          } else {
            SendOnStack(End);
#ifdef __x86_64__
            // A 64-bit function can use 128 bytes below its stack pointer.
            End -= 128;
#endif
          }

          const uintptr_t Begin = reinterpret_cast<uintptr_t>(Stack);
          if (!CHECK_IN_CHILD(Entered == 1) || !CHECK_IN_CHILD(EntryStack > Begin && EntryStack < reinterpret_cast<uintptr_t>(End)) ||
              // Like after a call by a function whose stack is aligned
              !CHECK_IN_CHILD((EntryStack + sizeof(void*)) % 16 == 0) || !CHECK_IN_CHILD(!Info || FXSave % 64 == 0) ||
              !CHECK_IN_CHILD(IsUnchanged(End, Stack + StackSize))) {
            dprintf(STDERR_FILENO, "In the child: the stack ends %d bytes lower\n", Shift);
            return false;
          }
        }
        return true;
      });
      CHECK(Status == 0);
    }
  }
}

// Programs use this value for the size of their alternate stacks.
TEST_CASE("signal frame: AT_MINSIGSTKSZ") {
  const size_t MinSize = getauxval(AT_MINSIGSTKSZ);
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag, MinSize);
    const int Status = RunInChild([&] {
      uint8_t* Stack = MapStack();
      SetHandler(SIGUSR1, OnSignal, SA_ONSTACK | InfoFlag);
      for (int Shift = 0; Shift < 64; ++Shift) {
        uint8_t* End = Stack + StackSize - Shift;
        SetAltStack(Stack, End - Stack);
        raise(SIGUSR1);
        const size_t Used = reinterpret_cast<uintptr_t>(End) - EntryStack;
        if (!CHECK_IN_CHILD(Entered == Shift + 1) || !CHECK_IN_CHILD(Used <= MinSize)) {
          dprintf(STDERR_FILENO, "In the child: %zu bytes used, the stack ends %d bytes lower\n", Used, Shift);
          return false;
        }
      }
      return true;
    });
    CHECK(Status == 0);
  }
}

// Linux doesn't write a frame below an alternate stack, and raises SIGSEGV instead. That one has no place either.
TEST_CASE("signal frame: overflow of the alternate stack") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    // The first frame fits, but not a second one
    const size_t Size = std::max<size_t>(2 * GetFrameSize(InfoFlag), 2048);
    // Also without this flag, a handler uses the alternate stack if the thread is on it already.
    for (int NestedFlag : {0, SA_ONSTACK}) {
      for (bool FaultHandler : {false, true}) {
        CAPTURE(InfoFlag, NestedFlag, FaultHandler, Size);
        uint8_t* Stack = MapStack();
        uint8_t* AltStack = Stack + StackSize - Size;
        const int Status = RunInChild([&] {
          if (!CHECK_IN_CHILD(SetAltStack(AltStack, Size) == 0)) {
            return false;
          }
          NestedSignal = SIGUSR2;
          NestedCount = 1;
          SetHandler(SIGUSR1, OnSignalNested, SA_ONSTACK | InfoFlag);
          SetHandler(SIGUSR2, OnSignalNested, NestedFlag | InfoFlag);
          if (FaultHandler) {
            SetHandler(SIGSEGV, OnSignalNested, NestedFlag | InfoFlag);
          }
          raise(SIGUSR1);
          return true;
        });
        CHECK(EndedBySegfault(Status));
        CHECK(IsUnchanged(Stack, AltStack));
        munmap(Stack, StackSize);
      }
    }
  }
}

TEST_CASE("signal frame: nested signals on an alternate stack that is long enough") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    const size_t Size = 3 * GetFrameSize(InfoFlag) + 4096;
    for (int NestedFlag : {0, SA_ONSTACK}) {
      CAPTURE(InfoFlag, NestedFlag, Size);
      uint8_t* Stack = MapStack();
      uint8_t* AltStack = Stack + StackSize - Size;
      const int Status = RunInChild([&] {
        SetAltStack(AltStack, Size);
        NestedSignal = SIGUSR2;
        SetHandler(SIGUSR1, OnSignalNested, SA_ONSTACK | InfoFlag);
        SetHandler(SIGUSR2, OnSignalNested, SA_NODEFER | NestedFlag | InfoFlag);
        for (int Round = 1; Round <= 3; ++Round) {
          NestedCount = 2;
          raise(SIGUSR1);
          if (!CHECK_IN_CHILD(Entered == 3 * Round) || !CHECK_IN_CHILD(Returned == 3 * Round)) {
            return false;
          }
        }
        return true;
      });
      CHECK(Status == 0);
      CHECK(IsUnchanged(Stack, AltStack));
      munmap(Stack, StackSize);
    }
  }
}

// The handler has no alternate stack then, so nothing limits the next frame.
TEST_CASE("signal frame: nested signals with SS_AUTODISARM") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    const size_t Size = std::max<size_t>(2 * GetFrameSize(InfoFlag), 2048);
    CAPTURE(InfoFlag, Size);
    const int Status = RunInChild([&] {
      uint8_t* Stack = MapStack();
      NestedSignal = SIGUSR2;
      SetHandler(SIGUSR1, OnSignalNested, SA_ONSTACK | InfoFlag);
      SetHandler(SIGUSR2, OnSignalNested, SA_ONSTACK | InfoFlag);
      for (int Round = 1; Round <= 3; ++Round) {
        // The return from a 32-bit handler without SA_SIGINFO doesn't set it again.
        if (!CHECK_IN_CHILD(SetAltStack(Stack + StackSize - Size, Size, static_cast<int>(SS_AUTODISARM)) == 0)) {
          return false;
        }
        NestedCount = 1;
        raise(SIGUSR1);
        if (!CHECK_IN_CHILD(Entered == 2 * Round) || !CHECK_IN_CHILD(Returned == 2 * Round)) {
          return false;
        }
      }
      return true;
    });
    CHECK(Status == 0);
  }
}

// It also has none if it runs on the normal stack, and then a nested handler with SA_ONSTACK stays there.
TEST_CASE("signal frame: SS_AUTODISARM and a handler without SA_ONSTACK") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag);
    const int Status = RunInChild([&] {
      uint8_t* Stack = MapStack();
      SetHandler(SIGUSR1, OnSignalAskStack, InfoFlag);
      SetHandler(SIGUSR2, OnSignal, SA_ONSTACK | InfoFlag);
      const uintptr_t Begin = reinterpret_cast<uintptr_t>(Stack);
      for (int Round = 1; Round <= 3; ++Round) {
        if (!CHECK_IN_CHILD(SetAltStack(Stack, StackSize, static_cast<int>(SS_AUTODISARM)) == 0)) {
          return false;
        }
        raise(SIGUSR1);
        if (!CHECK_IN_CHILD(Entered == Round) || !CHECK_IN_CHILD(StackFlags == SS_DISABLE) ||
            !CHECK_IN_CHILD(EntryStack < Begin || EntryStack > Begin + StackSize)) {
          return false;
        }

        stack_t Current {};
        sigaltstack(nullptr, &Current);
        // The return from a 32-bit handler without SA_SIGINFO doesn't set it again.
        const bool SetAgain = sizeof(void*) == 8 || InfoFlag != 0;
        if (!CHECK_IN_CHILD(Current.ss_flags == (SetAgain ? static_cast<int>(SS_AUTODISARM) : SS_DISABLE)) ||
            !CHECK_IN_CHILD(Current.ss_size == (SetAgain ? StackSize : 0))) {
          return false;
        }
      }
      return true;
    });
    CHECK(Status == 0);
  }
}
