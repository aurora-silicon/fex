// Signals whose frame goes to a page that also has running code, and signals that have no place for their frame.
//
// FEX write-protects pages with translated code, so writing the first kind of frame faults. The signal has to arrive like any other.
// With the second kind the signal is lost, and the thread gets a SIGSEGV instead. That one ends the process if no handler can run for it.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
constexpr size_t PageSize = 4096;
constexpr size_t StackPages = 16;

// How the running code gets its signal
enum class Source {
  Thread,  // Another thread sends it while the code runs in a loop
  Syscall, // The code sends it to itself
  Suspend, // It is pending, and the code calls rt_sigsuspend
  Fault,   // The code writes to a page without access
  Bus,     // The code writes to a page behind the end of a file
  Trap,    // The code has an int3
};

struct {
  std::atomic<uint32_t> Started;
  std::atomic<uint32_t> Handled;
  // Results of the loop whose register is changed
  std::atomic<uint32_t> Equal;
  std::atomic<uint32_t> Register;
} Flags;
static_assert(sizeof(Flags) == 16);

uint8_t* FaultPage;
int FaultFile = -1;
const sigset_t NoSignals {};

volatile int Count[NSIG];
volatile int LastCode;
void* volatile LastAddress;
volatile uintptr_t HandlerStack;

void OnSignal(int Signal) {
  HandlerStack = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
  Count[Signal] = Count[Signal] + 1;
  if (Signal == SIGSEGV) {
    mprotect(FaultPage, PageSize, PROT_READ | PROT_WRITE);
    ftruncate(FaultFile, PageSize);
  }
  Flags.Handled = 1;
}

void OnSignalInfo(int Signal, siginfo_t* Info, void*) {
  LastCode = Info->si_code;
  LastAddress = Info->si_addr;
  OnSignal(Signal);
}

// Also sends SIGUSR1 after a fault, which has to be in this handler's mask, so that it only arrives when this returns
void OnFaultRaise(int Signal, siginfo_t* Info, void* Context) {
  OnSignalInfo(Signal, Info, Context);
  if (Info->si_code != SI_KERNEL) {
    raise(SIGUSR1);
  }
}

// Changes the loop that the thread was in to a nop and a ret, and returns to it
uint8_t* volatile LoopCode;
void OnFaultChangeCode(int Signal, siginfo_t* Info, void*) {
  LastCode = Info->si_code;
  Count[Signal] = Count[Signal] + 1;
  LoopCode[0] = 0x90;
  LoopCode[1] = 0xC3;
}

// Changes the upper bits of a register, but not its lowest byte
constexpr uint32_t UpperBits = 0xABCD'0000;
void OnFaultChangeRegister(int Signal, siginfo_t* Info, void* Context) {
  auto& Registers = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  LastCode = Info->si_code;
  Count[Signal] = Count[Signal] + 1;
#ifdef __x86_64__
  Registers[REG_RDX] |= UpperBits;
#else
  Registers[REG_EDX] |= UpperBits;
#endif
  Flags.Handled = 1;
}

void SetFaultHandler(void (*Handler)(int, siginfo_t*, void*)) {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigaction(SIGSEGV, &Action, nullptr);
}

void SetHandler(int Signal, int SignalFlags) {
  struct sigaction Action {};
  Action.sa_flags = SignalFlags;
  if (SignalFlags & SA_SIGINFO) {
    Action.sa_sigaction = OnSignalInfo;
  } else {
    Action.sa_handler = OnSignal;
  }
  sigaction(Signal, &Action, nullptr);
}

void SetAltStack(uint8_t* Begin, uint8_t* End) {
  stack_t Stack {};
  Stack.ss_sp = Begin;
  Stack.ss_size = End - Begin;
  sigaltstack(&Stack, nullptr);
}

int ChangeMask(int How, int Signal) {
  sigset_t Set;
  sigemptyset(&Set);
  sigaddset(&Set, Signal);
  return sigprocmask(How, &Set, nullptr);
}

bool IsBlocked(int Signal) {
  sigset_t Set;
  sigprocmask(SIG_BLOCK, nullptr, &Set);
  return sigismember(&Set, Signal) == 1;
}

bool HasHandler(int Signal) {
  struct sigaction Action {};
  sigaction(Signal, nullptr, &Action);
  return Action.sa_handler != SIG_DFL;
}

uint8_t* Map(size_t Pages) {
  return static_cast<uint8_t*>(mmap(nullptr, Pages * PageSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
}

// Maps an empty file there, so that each access raises SIGBUS. Returns the file.
int MapEmptyFile(uint8_t* Begin, size_t Size) {
  const int File = memfd_create("empty", 0);
  mmap(Begin, Size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, File, 0);
  return File;
}

// Why a stack can't be written
enum class Reason {
  NoAccess,
  EmptyFile,
};

void MakeUnusable(uint8_t* Begin, size_t Size, Reason Why) {
  if (Why == Reason::EmptyFile) {
    close(MapEmptyFile(Begin, Size));
  } else {
    mprotect(Begin, Size, PROT_NONE);
  }
}

struct Emitter {
  uint8_t* Cursor;

  void Bytes(std::initializer_list<uint8_t> Data) {
    for (uint8_t Byte : Data) {
      *Cursor++ = Byte;
    }
  }

  void Move32(uint8_t Opcode, uint32_t Value) {
    Bytes({Opcode});
    memcpy(Cursor, &Value, sizeof(Value));
    Cursor += sizeof(Value);
  }

  // mov rax/eax, Address
  void MoveAddress(const void* Address) {
#ifdef __x86_64__
    Bytes({0x48});
#endif
    Bytes({0xB8});
    memcpy(Cursor, &Address, sizeof(Address));
    Cursor += sizeof(Address);
  }
};

void EmitCode(uint8_t* Code, Source From) {
  Emitter Emit {Code};
  switch (From) {
  case Source::Thread:
    Emit.MoveAddress(&Flags);
    Emit.Bytes({0xC7, 0x00, 0x01, 0x00, 0x00, 0x00}); // mov dword ptr [rax], 1
    Emit.Bytes({0x83, 0x78, 0x04, 0x00});             // cmp dword ptr [rax + 4], 0
    Emit.Bytes({0x74, 0xFA});                         // je to the cmp
    break;
  case Source::Syscall:
#ifdef __x86_64__
    Emit.Move32(0xBF, getpid());              // mov edi
    Emit.Move32(0xBE, ::syscall(SYS_gettid)); // mov esi
    Emit.Move32(0xBA, SIGUSR1);               // mov edx
    Emit.Move32(0xB8, SYS_tgkill);            // mov eax
    Emit.Bytes({0x0F, 0x05});                 // syscall
#else
    Emit.Bytes({0x53});                       // push ebx
    Emit.Move32(0xBB, getpid());              // mov ebx
    Emit.Move32(0xB9, ::syscall(SYS_gettid)); // mov ecx
    Emit.Move32(0xBA, SIGUSR1);               // mov edx
    Emit.Move32(0xB8, SYS_tgkill);            // mov eax
    Emit.Bytes({0xCD, 0x80});                 // int 0x80
    Emit.Bytes({0x5B});                       // pop ebx
#endif
    break;
  case Source::Suspend:
#ifdef __x86_64__
    Emit.MoveAddress(&NoSignals);
    Emit.Bytes({0x48, 0x89, 0xC7});       // mov rdi, rax
    Emit.Move32(0xBE, 8);                 // mov esi
    Emit.Move32(0xB8, SYS_rt_sigsuspend); // mov eax
    Emit.Bytes({0x0F, 0x05});             // syscall
#else
    Emit.Bytes({0x53}); // push ebx
    Emit.MoveAddress(&NoSignals);
    Emit.Bytes({0x89, 0xC3});             // mov ebx, eax
    Emit.Move32(0xB9, 8);                 // mov ecx
    Emit.Move32(0xB8, SYS_rt_sigsuspend); // mov eax
    Emit.Bytes({0xCD, 0x80});             // int 0x80
    Emit.Bytes({0x5B});                   // pop ebx
#endif
    break;
  case Source::Fault:
  case Source::Bus:
    Emit.MoveAddress(FaultPage);
    Emit.Bytes({0xC7, 0x00, 0x01, 0x00, 0x00, 0x00}); // mov dword ptr [rax], 1
    break;
  case Source::Trap:
    Emit.Bytes({0xCC}); // int3
    break;
  }
  Emit.Bytes({0xC3}); // ret
}

// A loop that adds a constant to the sum and then changes the constant for its next iteration, while the only copy of an x87 register is
// in the translation. After the change it loads from the page without access.
void EmitChangingLoop(uint8_t* Code, uint32_t* Sum, uint8_t Iterations) {
  Emitter Emit {Code};
  Emit.Bytes({0xD9, 0xEE});      // fldz
  Emit.Move32(0xB9, Iterations); // mov ecx
  uint8_t* Loop = Emit.Cursor;
  Emit.Move32(0xBA, 1); // mov edx
  uint8_t* Constant = Emit.Cursor - sizeof(uint32_t);
  // So that it's clear that the change isn't in what follows it
  for (int i = 0; i < 32; ++i) {
    Emit.Bytes({0x90});
  }
  Emit.MoveAddress(Sum);
  Emit.Bytes({0x01, 0x10}); // add dword ptr [rax], edx
  Emit.Bytes({0xD9, 0xE8}); // fld1
  Emit.Bytes({0xDE, 0xC1}); // faddp
  Emit.MoveAddress(Constant);
  Emit.Bytes({0xFF, 0x00}); // inc dword ptr [rax]
  Emit.MoveAddress(FaultPage);
  Emit.Bytes({0x8B, 0x10});                                           // mov edx, dword ptr [rax]
  Emit.Bytes({0xFF, 0xC9});                                           // dec ecx
  Emit.Bytes({0x75, static_cast<uint8_t>(Loop - (Emit.Cursor + 2))}); // jnz to the loop
  Emit.Bytes({0xDD, 0xD8});                                           // fstp st(0)
  Emit.Bytes({0xC3});                                                 // ret
}

void EmitEndlessLoop(uint8_t* Code) {
  Emitter Emit {Code};
  Emit.MoveAddress(&Flags);
  Emit.Bytes({0xC7, 0x00, 0x01, 0x00, 0x00, 0x00}); // mov dword ptr [rax], 1
  LoopCode = Emit.Cursor;
  Emit.Bytes({0xEB, 0xFE}); // jmp to itself
}

// A loop until the handler has run. It looks at the lowest byte of a register that has a zero-extended byte since before the loop, so FEX
// can use the whole register for that.
constexpr uint8_t LowByte = 5;
void EmitRegisterLoop(uint8_t* Code) {
  Emitter Emit {Code};
  Emit.MoveAddress(&LowByte);
  Emit.Bytes({0x0F, 0xB6, 0x10}); // movzx edx, byte ptr [rax]
  Emit.MoveAddress(&Flags);
  Emit.Bytes({0xC7, 0x00, 0x01, 0x00, 0x00, 0x00}); // mov dword ptr [rax], 1
  uint8_t* Loop = Emit.Cursor;
  Emit.Bytes({0x8B, 0x48, 0x04});                                     // mov ecx, dword ptr [rax + 4]
  Emit.Bytes({0x80, 0xFA, LowByte});                                  // cmp dl, 5
  Emit.Bytes({0x0F, 0x94, 0x40, 0x08});                               // sete byte ptr [rax + 8]
  Emit.Bytes({0x85, 0xC9});                                           // test ecx, ecx
  Emit.Bytes({0x74, static_cast<uint8_t>(Loop - (Emit.Cursor + 2))}); // je to the loop
  Emit.Bytes({0x89, 0x50, 0x0C});                                     // mov dword ptr [rax + 12], edx
  Emit.Bytes({0xC3});                                                 // ret
}

void CallOnStack(const uint8_t* Code, uint8_t* Stack) {
#ifdef __x86_64__
  __asm volatile(R"(
    mov rbx, rsp
    mov rsp, %[Stack]
    call %[Code]
    mov rsp, rbx
  )"
                 : [Stack] "+S"(Stack), [Code] "+D"(Code)
                 :
                 : "rax", "rbx", "rcx", "rdx", "r8", "r9", "r10", "r11", "cc", "memory");
#else
  __asm volatile(R"(
    mov ebx, esp
    mov esp, %[Stack]
    call %[Code]
    mov esp, ebx
  )"
                 : [Stack] "+S"(Stack), [Code] "+D"(Code)
                 :
                 : "eax", "ebx", "ecx", "edx", "cc", "memory");
#endif
}

void* SendWhenStarted(void* Thread) {
  while (!Flags.Started) {
    usleep(100);
  }
  pthread_kill(*static_cast<pthread_t*>(Thread), SIGUSR1);
  return nullptr;
}

// Another thread sends SIGUSR1 when the code has started
void RunWithSender(const uint8_t* Code, uint8_t* Stack) {
  Flags.Started = 0;
  Flags.Handled = 0;
  Flags.Equal = 0;
  Flags.Register = 0;
  pthread_t Self = pthread_self();
  pthread_t Sender {};
  pthread_create(&Sender, nullptr, SendWhenStarted, &Self);
  CallOnStack(Code, Stack);
  pthread_join(Sender, nullptr);
}

// Writes the code and runs it on the given stack
void RunCode(uint8_t* Code, uint8_t* Stack, Source From) {
  Flags.Started = 0;
  Flags.Handled = 0;
  if (From == Source::Bus) {
    close(FaultFile);
    FaultFile = MapEmptyFile(FaultPage, PageSize);
  } else {
    mprotect(FaultPage, PageSize, PROT_NONE);
  }
  EmitCode(Code, From);

  pthread_t Self = pthread_self();
  pthread_t Sender {};
  if (From == Source::Thread) {
    pthread_create(&Sender, nullptr, SendWhenStarted, &Self);
  }
  CallOnStack(Code, Stack);
  if (From == Source::Thread) {
    pthread_join(Sender, nullptr);
  }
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
    FaultPage = Map(1);
    _exit(Case() ? 0 : 1);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return Status;
}

bool EndedBySegfault(int Status) {
  return WIFSIGNALED(Status) && WTERMSIG(Status) == SIGSEGV;
}

// A stack that ends close to a page that can't be written, on a page that also has the code
struct ShortStack {
  uint8_t* Pages = Map(2);
  uint8_t* Pointer = Pages + PageSize + 256;
  uint8_t* Code = Pages + PageSize + 3072;

  explicit ShortStack(Reason Why = Reason::NoAccess) {
    MakeUnusable(Pages, PageSize, Why);
  }
};

void SetLargeAltStack() {
  uint8_t* Stack = Map(StackPages);
  SetAltStack(Stack, Stack + StackPages * PageSize);
}
} // namespace

TEST_CASE("signal frame on a page with running code") {
  for (bool AltStack : {false, true}) {
    for (int InfoFlag : {0, SA_SIGINFO}) {
      for (Source From : {Source::Thread, Source::Syscall, Source::Fault}) {
        CAPTURE(AltStack, InfoFlag, static_cast<int>(From));
        const int Status = RunInChild([&] {
          uint8_t* Stack = Map(StackPages);
          uint8_t* LastPage = Stack + (StackPages - 1) * PageSize;
          uint8_t* StackEnd = LastPage + 2048;
          uint8_t* Code = LastPage + 3072;
          uint8_t* OtherStackEnd = Map(StackPages) + StackPages * PageSize;

          if (AltStack) {
            SetAltStack(Stack, StackEnd);
          }
          const int Signal = From == Source::Fault ? SIGSEGV : SIGUSR1;
          SetHandler(Signal, InfoFlag | (AltStack ? SA_ONSTACK : 0));

          // FEX handles a page differently after some faults, so go on for a few more
          for (int Round = 1; Round <= 8; ++Round) {
            RunCode(Code, AltStack ? OtherStackEnd : StackEnd, From);
            if (!CHECK_IN_CHILD(Count[Signal] == Round) || !CHECK_IN_CHILD(HandlerStack >= reinterpret_cast<uintptr_t>(Stack)) ||
                !CHECK_IN_CHILD(HandlerStack < reinterpret_cast<uintptr_t>(StackEnd))) {
              return false;
            }
          }
          return true;
        });
        CHECK(Status == 0);
      }
    }
  }
}

TEST_CASE("SIGSEGV from another thread while a signal frame is written") {
  const int Status = RunInChild([] {
    static std::atomic<bool> Stop;
    SetHandler(SIGUSR1, 0);
    SetHandler(SIGSEGV, 0);

    pthread_t Self = pthread_self();
    pthread_t Sender {};
    pthread_create(
      &Sender, nullptr,
      [](void* Thread) -> void* {
        while (!Stop) {
          pthread_kill(*static_cast<pthread_t*>(Thread), SIGSEGV);
          usleep(50);
        }
        return nullptr;
      },
      &Self);

    // The other thread can be late, so go on until some of its signals have arrived
    int Rounds = 0;
    for (; (Rounds < 500 || Count[SIGSEGV] < 50) && Count[SIGUSR1] == Rounds; ++Rounds) {
      uint8_t* Stack = Map(StackPages);
      uint8_t* LastPage = Stack + (StackPages - 1) * PageSize;
      RunCode(LastPage + 3072, LastPage + 2048, Source::Syscall);
      munmap(Stack, StackPages * PageSize);
    }
    Stop = true;
    pthread_join(Sender, nullptr);
    if (Count[SIGUSR1] != Rounds) {
      dprintf(STDERR_FILENO, "In the child: SIGUSR1 was sent %d times and handled %d times, and it is %s\n", Rounds, Count[SIGUSR1],
              IsBlocked(SIGUSR1) ? "blocked" : "not blocked");
      return false;
    }
    return true;
  });
  CHECK(Status == 0);
}

TEST_CASE("no place for the signal frame, no handler can run for SIGSEGV") {
  enum class State { Default, Ignored, Blocked };
  for (State FaultState : {State::Default, State::Ignored, State::Blocked}) {
    for (int InfoFlag : {0, SA_SIGINFO}) {
      for (Source From : {Source::Thread, Source::Syscall}) {
        CAPTURE(static_cast<int>(FaultState), InfoFlag, static_cast<int>(From));
        const int Status = RunInChild([&] {
          ShortStack Stack {};
          SetHandler(SIGUSR1, InfoFlag);
          if (FaultState == State::Ignored) {
            signal(SIGSEGV, SIG_IGN);
          } else if (FaultState == State::Blocked) {
            SetLargeAltStack();
            SetHandler(SIGSEGV, SA_ONSTACK);
            ChangeMask(SIG_BLOCK, SIGSEGV);
          }
          RunCode(Stack.Code, Stack.Pointer, From);
          return true;
        });
        CHECK(EndedBySegfault(Status));
      }
    }
  }
}

TEST_CASE("no place for the signal frame, SIGSEGV has a handler on another stack") {
  for (Reason Why : {Reason::NoAccess, Reason::EmptyFile}) {
    for (int InfoFlag : {0, SA_SIGINFO}) {
      for (Source From : {Source::Thread, Source::Syscall, Source::Suspend, Source::Trap, Source::Bus}) {
        CAPTURE(static_cast<int>(Why), InfoFlag, static_cast<int>(From));
        const int Status = RunInChild([&] {
          ShortStack Stack {Why};
          SetLargeAltStack();
          SetHandler(SIGUSR1, InfoFlag);
          SetHandler(SIGTRAP, InfoFlag);
          SetHandler(SIGBUS, InfoFlag);
          SetHandler(SIGSEGV, SA_SIGINFO | SA_ONSTACK);
          if (From == Source::Suspend) {
            ChangeMask(SIG_BLOCK, SIGUSR1);
          }

          // The code goes on after the handler, and the next signal gets the same
          for (int Round = 1; Round <= 3; ++Round) {
            LastCode = 0;
            LastAddress = FaultPage;
            if (From == Source::Suspend) {
              raise(SIGUSR1);
            }
            RunCode(Stack.Code, Stack.Pointer, From);
            if (!CHECK_IN_CHILD(Count[SIGUSR1] == 0) || !CHECK_IN_CHILD(Count[SIGTRAP] == 0) || !CHECK_IN_CHILD(Count[SIGBUS] == 0) ||
                !CHECK_IN_CHILD(Count[SIGSEGV] == Round) || !CHECK_IN_CHILD(LastCode == SI_KERNEL) ||
                !CHECK_IN_CHILD(LastAddress == nullptr) || !CHECK_IN_CHILD(IsBlocked(SIGUSR1) == (From == Source::Suspend))) {
              return false;
            }
          }
          return true;
        });
        CHECK(Status == 0);
      }
    }
  }
}

TEST_CASE("no place for the signal frame, SA_RESETHAND") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag);
    const int Status = RunInChild([&] {
      ShortStack Stack {};
      SetLargeAltStack();
      SetHandler(SIGUSR1, InfoFlag | SA_RESETHAND);
      SetHandler(SIGSEGV, SA_SIGINFO | SA_ONSTACK | SA_RESETHAND);
      RunCode(Stack.Code, Stack.Pointer, Source::Syscall);
      return CHECK_IN_CHILD(Count[SIGUSR1] == 0) && CHECK_IN_CHILD(Count[SIGSEGV] == 1) && CHECK_IN_CHILD(!HasHandler(SIGUSR1)) &&
             CHECK_IN_CHILD(!HasHandler(SIGSEGV));
    });
    CHECK(Status == 0);
  }
}

// When code changes itself while the only copy of a register is in its translation, FEX goes on with that until it next checks for
// signals. A signal without a place for its frame arrives there, and the old translation mustn't go on after it.
TEST_CASE("no place for the signal frame in a loop that changes itself") {
  const int Status = RunInChild([] {
    ShortStack Stack {};
    SetLargeAltStack();
    SetHandler(SIGUSR1, 0);
    struct sigaction Action {};
    Action.sa_sigaction = OnFaultRaise;
    Action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaddset(&Action.sa_mask, SIGUSR1);
    sigaction(SIGSEGV, &Action, nullptr);

    for (int Round = 1; Round <= 8; ++Round) {
      constexpr uint32_t Iterations = 20;
      uint32_t Sum = 0;
      uint8_t* Code = Map(1);
      EmitChangingLoop(Code, &Sum, Iterations);
      mprotect(FaultPage, PageSize, PROT_NONE);
      CallOnStack(Code, Stack.Pointer);
      // One for the page without access, and one for SIGUSR1
      if (!CHECK_IN_CHILD(Count[SIGUSR1] == 0) || !CHECK_IN_CHILD(Count[SIGSEGV] == 2 * Round) ||
          !CHECK_IN_CHILD(Sum == Iterations * (Iterations + 1) / 2)) {
        return false;
      }
    }
    return true;
  });
  CHECK(Status == 0);
}

// The handler for the SIGSEGV can change the interrupted code, and returns to the same address.
TEST_CASE("no place for the signal frame, the SIGSEGV handler changes the code") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    for (bool SamePage : {true, false}) {
      CAPTURE(InfoFlag, SamePage);
      const int Status = RunInChild([&] {
        ShortStack Stack {};
        uint8_t* Code = SamePage ? Stack.Code : Map(1);
        SetLargeAltStack();
        SetHandler(SIGUSR1, InfoFlag);
        SetFaultHandler(OnFaultChangeCode);
        for (int Round = 1; Round <= 5; ++Round) {
          EmitEndlessLoop(Code);
          // The old loop would never end
          RunWithSender(Code, Stack.Pointer);
          if (!CHECK_IN_CHILD(Count[SIGUSR1] == 0) || !CHECK_IN_CHILD(Count[SIGSEGV] == Round) || !CHECK_IN_CHILD(LastCode == SI_KERNEL)) {
            return false;
          }
        }
        return true;
      });
      CHECK(Status == 0);
    }
  }
}

TEST_CASE("no place for the signal frame, the SIGSEGV handler changes a register") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag);
    const int Status = RunInChild([&] {
      ShortStack Stack {};
      uint8_t* Code = Map(1);
      SetLargeAltStack();
      SetHandler(SIGUSR1, InfoFlag);
      SetFaultHandler(OnFaultChangeRegister);
      EmitRegisterLoop(Code);
      for (int Round = 1; Round <= 5; ++Round) {
        RunWithSender(Code, Stack.Pointer);
        if (!CHECK_IN_CHILD(Count[SIGUSR1] == 0) || !CHECK_IN_CHILD(Count[SIGSEGV] == Round) || !CHECK_IN_CHILD(LastCode == SI_KERNEL) ||
            !CHECK_IN_CHILD(Flags.Register == (UpperBits | LowByte)) || !CHECK_IN_CHILD(Flags.Equal == 1)) {
          return false;
        }
      }
      return true;
    });
    CHECK(Status == 0);
  }
}

TEST_CASE("no place for the signal frame, SIGSEGV has a handler on the same stack") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    for (Source From : {Source::Thread, Source::Syscall, Source::Fault}) {
      CAPTURE(InfoFlag, static_cast<int>(From));
      const int Status = RunInChild([&] {
        ShortStack Stack {};
        SetHandler(SIGUSR1, InfoFlag);
        SetHandler(SIGSEGV, InfoFlag);
        RunCode(Stack.Code, Stack.Pointer, From);
        return true;
      });
      CHECK(EndedBySegfault(Status));
    }
  }
}

TEST_CASE("alternate stack that can't be written") {
  for (Reason Why : {Reason::NoAccess, Reason::EmptyFile}) {
    for (int InfoFlag : {0, SA_SIGINFO}) {
      for (Source From : {Source::Thread, Source::Syscall, Source::Fault, Source::Bus}) {
        CAPTURE(static_cast<int>(Why), InfoFlag, static_cast<int>(From));
        const int Status = RunInChild([&] {
          uint8_t* AltStack = Map(StackPages);
          MakeUnusable(AltStack, StackPages * PageSize, Why);
          SetAltStack(AltStack, AltStack + StackPages * PageSize);
          SetHandler(SIGUSR1, InfoFlag | SA_ONSTACK);
          SetHandler(SIGBUS, InfoFlag | SA_ONSTACK);
          SetHandler(SIGSEGV, InfoFlag | SA_ONSTACK);
          RunCode(Map(1), Map(StackPages) + StackPages * PageSize, From);
          return true;
        });
        CHECK(EndedBySegfault(Status));
      }
    }
  }
}

// Sets the handler without glibc, which always adds SA_RESTORER
static void SetHandlerWithoutRestorer(int Signal, int SignalFlags) {
  struct {
    void* Handler;
    unsigned long Flags;
    void* Restorer;
    uint64_t Mask;
  } Action {};
  Action.Handler = SignalFlags & SA_SIGINFO ? reinterpret_cast<void*>(OnSignalInfo) : reinterpret_cast<void*>(OnSignal);
  Action.Flags = SignalFlags;
  ::syscall(SYS_rt_sigaction, Signal, &Action, nullptr, sizeof(Action.Mask));
}

TEST_CASE("handler without SA_RESTORER") {
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag);
    const int Status = RunInChild([&] {
      SetHandlerWithoutRestorer(SIGUSR1, InfoFlag);
      SetHandler(SIGSEGV, SA_SIGINFO);
      for (int Round = 1; Round <= 3; ++Round) {
        raise(SIGUSR1);
#ifdef __x86_64__
        // There is no address that the handler could return to, so there is no frame.
        if (!CHECK_IN_CHILD(Count[SIGUSR1] == 0) || !CHECK_IN_CHILD(Count[SIGSEGV] == Round) || !CHECK_IN_CHILD(LastCode == SI_KERNEL) ||
            !CHECK_IN_CHILD(LastAddress == nullptr)) {
          return false;
        }
#else
        // It returns to the VDSO.
        if (!CHECK_IN_CHILD(Count[SIGUSR1] == Round) || !CHECK_IN_CHILD(Count[SIGSEGV] == 0)) {
          return false;
        }
#endif
      }
      return true;
    });
    CHECK(Status == 0);

#ifdef __x86_64__
    CHECK(EndedBySegfault(RunInChild([&] {
      SetHandlerWithoutRestorer(SIGUSR1, InfoFlag);
      SetHandlerWithoutRestorer(SIGSEGV, InfoFlag);
      raise(SIGUSR1);
      return true;
    })));
#endif
  }
}
