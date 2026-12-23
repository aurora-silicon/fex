// SPDX-License-Identifier: MIT
// After another thread changed code, x86 runs the new code from the next serializing instruction on. On Linux, the return from a signal
// handler is one, too. That has to hold for a thread that is in the middle of the changed code, and for one that is about to enter it.

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <pthread.h>
#include <sys/mman.h>
#include <thread>
#include <ucontext.h>

#include <catch2/catch_test_macros.hpp>

#ifdef __x86_64__
#define REG "r"
#define REG_PC REG_RIP
#else
#define REG "e"
#define REG_PC REG_EIP
#endif

namespace {
constexpr size_t PAGE = 4096;

// Never unmapped, so that each test has new addresses: FEX treats a page differently if its code changes often.
uint8_t* Allocate(size_t Size) {
  auto Base = mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Base != MAP_FAILED);
  return static_cast<uint8_t*>(Base);
}

struct CodeWriter {
  uint8_t* Next;

  void Add(std::initializer_list<uint8_t> Bytes) {
    for (auto Byte : Bytes) {
      *Next++ = Byte;
    }
  }

  template<typename T>
  void AddValue(T Value) {
    memcpy(Next, &Value, sizeof(Value));
    Next += sizeof(Value);
  }

  void Call(const uint8_t* Function) {
#ifdef __x86_64__
    Add({0x48});
#endif
    Add({0xB8}); // mov rax, Function
    AddValue(Function);
    Add({0xFF, 0xD0}); // call rax
  }

  // Returns the address of the value. It is aligned, so that it can be written at once.
  uint32_t* ReturnOne() {
    while (reinterpret_cast<uintptr_t>(Next + 1) % sizeof(uint32_t)) {
      Add({0x90});
    }
    Add({0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}); // mov eax, 1; ret
    return reinterpret_cast<uint32_t*>(Next - 5);
  }
};

void Change(uint32_t* Value) {
  std::atomic_ref(*Value).store(2);
}

uint32_t Run(const uint8_t* Code, void* DI, const void* SI = nullptr, uintptr_t CX = 0) {
  auto AX = reinterpret_cast<uintptr_t>(Code);
  uintptr_t DX = 0;
  // The compiler can have values in the 128 bytes below the stack pointer. BX isn't in the list, as 32-bit code can need it.
  asm volatile("sub " REG "sp, 128\n"
               "push " REG "bx\n"
               "call " REG "ax\n"
               "pop " REG "bx\n"
               "add " REG "sp, 128\n"
               : "+a"(AX), "+c"(CX), "+d"(DX), "+D"(DI), "+S"(SI)::"cc", "memory");
  return AX;
}

struct SharedFlags {
  std::atomic<uint32_t> Waiting;
  std::atomic<uint32_t> Written;
  std::atomic<uint32_t> WaitingInCall;
  std::atomic<uint32_t> Handled;

  void Reset() {
    for (auto Flag : {&Waiting, &Written, &WaitingInCall, &Handled}) {
      Flag->store(0);
    }
  }
};

// Sets the flag at Offset and waits for the one behind it. DI = SharedFlags
void WriteWait(CodeWriter& Code, uint8_t Offset) {
  Code.Add({0xC7, 0x47, Offset, 0x01, 0x00, 0x00, 0x00});         // mov dword ptr [rdi + Offset], 1
  Code.Add({0xF3, 0x90});                                         // pause
  Code.Add({0x83, 0x7F, static_cast<uint8_t>(Offset + 4), 0x00}); // cmp dword ptr [rdi + Offset + 4], 0
  Code.Add({0x74, 0xF8});                                         // je -8
}

void WriteNothing(CodeWriter&) { }

void WriteWaitForHandler(CodeWriter& Code) {
  WriteWait(Code, offsetof(SharedFlags, WaitingInCall));
}

void WriteCPUID(CodeWriter& Code) {
  Code.Add({0x31, 0xC0, 0x0F, 0xA2}); // xor eax, eax; cpuid
}

void WriteSERIALIZE(CodeWriter& Code) {
  Code.Add({0x0F, 0x01, 0xE8});
}

// Goes on behind itself
void WriteIRET(CodeWriter& Code) {
#ifdef __x86_64__
  Code.Add({
    0x48, 0x89, 0xE0,                         // mov rax, rsp
    0x8C, 0xD1,                               // mov ecx, ss
    0x51,                                     // push rcx
    0x50,                                     // push rax
    0x9C,                                     // pushfq
    0x8C, 0xC9,                               // mov ecx, cs
    0x51,                                     // push rcx
    0x48, 0x8D, 0x0D, 0x03, 0x00, 0x00, 0x00, // lea rcx, [rip + 3]
    0x51,                                     // push rcx
    0x48, 0xCF,                               // iretq
  });
#else
  const auto Target = Code.Next + 8;
  Code.Add({0x9C, 0x0E, 0x68}); // pushfd; push cs; push Target
  Code.AddValue(Target);
  Code.Add({0xCF}); // iretd
#endif
}

using WriteFunction = void (*)(CodeWriter&);

struct {
  const char* Name;
  WriteFunction Write;
} const Instructions[] = {
  {"CPUID", WriteCPUID},
  {"IRET", WriteIRET},
  {"SERIALIZE", WriteSERIALIZE},
};

struct CPUIDResult {
  uint32_t EAX, EBX, ECX, EDX;
};

CPUIDResult CPUID(uint32_t Leaf) {
  CPUIDResult Result {.EAX = Leaf, .ECX = 0};
  asm volatile("cpuid" : "+a"(Result.EAX), "=b"(Result.EBX), "+c"(Result.ECX), "=d"(Result.EDX));
  return Result;
}

bool HasSERIALIZE() {
  return CPUID(0).EAX >= 7 && (CPUID(7).EDX & (1U << 14));
}

bool IsFEX() {
  return CPUID(0x4000'0000).EBX == 0x4958'4546; // "FEXI"
}

// Waits until SharedFlags::Written is set, serializes, and returns 1
struct WaitingCode {
  uint8_t* Function = Allocate(PAGE * 2);
  uint32_t* Value;

  // With InCall, it serializes in a function that it calls. That one is on another page and doesn't change.
  WaitingCode(WriteFunction WriteSerialize, bool InCall) {
    CodeWriter Code {Function};
    WriteWait(Code, offsetof(SharedFlags, Waiting));
    if (InCall) {
      const auto Callee = Function + PAGE;
      CodeWriter CalleeCode {Callee};
      WriteSerialize(CalleeCode);
      CalleeCode.Add({0xC3}); // ret
      Code.Call(Callee);
    } else {
      WriteSerialize(Code);
    }
    Value = Code.ReturnOne();
  }

  // Changes the value while another thread waits in front of it. Returns what that thread got.
  template<typename F>
  uint32_t RunAndChange(SharedFlags& Flags, F&& AfterChange) {
    uint32_t Result = 0;
    std::thread Runner([&] { Result = Run(Function, &Flags); });
    while (!Flags.Waiting.load()) { }
    Change(Value);
    AfterChange(Runner);
    Runner.join();
    return Result;
  }
};

void TestInstructions(bool InCall) {
  for (const auto& Instruction : Instructions) {
    if (Instruction.Write == WriteSERIALIZE && !HasSERIALIZE()) {
      WARN("The CPU doesn't have SERIALIZE");
      continue;
    }
    CAPTURE(Instruction.Name);
    WaitingCode Code(Instruction.Write, InCall);
    SharedFlags Flags {};
    CHECK(Code.RunAndChange(Flags, [&](std::thread&) { Flags.Written.store(1); }) == 2);
  }
}

struct SignalHandler {
  int Signal;
  struct sigaction Old {};

  SignalHandler(int Signal, void (*Handler)(int, siginfo_t*, void*))
    : Signal(Signal) {
    struct sigaction Action {};
    Action.sa_flags = SA_SIGINFO;
    Action.sa_sigaction = Handler;
    REQUIRE(sigaction(Signal, &Action, &Old) == 0);
  }
  ~SignalHandler() {
    sigaction(Signal, &Old, nullptr);
  }
};

SharedFlags SignalFlags;

// For the test with a signal at the start of a function
struct {
  const uint8_t* Function;
  uint32_t* Value;
  std::atomic<uint32_t> Changed;
  std::atomic<uint32_t> Handled;
} Entered;

// For the test with a fault
struct {
  uint8_t* Page;
  uint32_t* Value;
} Fault;
} // namespace

TEST_CASE("SMC serialize: Instruction in the changed code") {
  TestInstructions(false);
}

TEST_CASE("SMC serialize: Instruction in a function that the changed code calls") {
  // FEX remembers which translation the call returns to
  TestInstructions(true);
}

TEST_CASE("SMC serialize: Return from a signal handler") {
  // Only the handler lets the thread go on
  void (*Handler)(int, siginfo_t*, void*) = nullptr;
  SECTION("Plain") {
    Handler = [](int, siginfo_t*, void*) {
      SignalFlags.Written.store(1);
      SignalFlags.Handled.store(1);
    };
  }
  SECTION("The handler serializes itself") {
    Handler = [](int, siginfo_t*, void*) {
      CPUID(0);
      SignalFlags.Written.store(1);
      SignalFlags.Handled.store(1);
    };
  }
  SignalHandler Guard(SIGUSR1, Handler);

  for (const bool InCall : {false, true}) {
    CAPTURE(InCall);
    SignalFlags.Reset();
    WaitingCode Code(InCall ? WriteWaitForHandler : WriteNothing, InCall);
    CHECK(Code.RunAndChange(SignalFlags, [&](std::thread& Runner) {
      if (InCall) {
        SignalFlags.Written.store(1);
        while (!SignalFlags.WaitingInCall.load()) { }
      }
      pthread_kill(Runner.native_handle(), SIGUSR1);
    }) == 2);
  }
}

TEST_CASE("SMC serialize: Signal while a function is translated") {
  if (std::thread::hardware_concurrency() < 2) {
    WARN("Needs two CPUs, or every signal comes too late");
    return;
  }

  // The handler changes the function that is about to run. A signal that arrives during the translation is taken right after it, before FEX
  // enters the function. If it arrives a few instructions later, FEX takes it inside. That is rare, so with this many changes, most of
  // them came from the first case.
  constexpr uint32_t WantedChanges = 20;
  constexpr uint32_t Attempts = 2000;
  constexpr uint32_t Stop = ~0U;
  // Enough to take longer than the signal, but still one translation
  constexpr uint32_t NumInstructions = 450;
  // Different in each function and in each run, as FEX could load the function from its disk cache otherwise
  auto Constant = static_cast<uint32_t>(std::chrono::steady_clock::now().time_since_epoch().count());

  SignalHandler Guard(SIGUSR1, [](int, siginfo_t*, void* Context) {
    const auto PC = static_cast<uintptr_t>(static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_PC]);
    // Not if the instruction with the value has already run
    if (PC >= reinterpret_cast<uintptr_t>(Entered.Function) && PC < reinterpret_cast<uintptr_t>(Entered.Value)) {
      Change(Entered.Value);
      Entered.Changed.store(1);
    }
    Entered.Handled.store(1);
  });

  // FEX looks up the target of an indirect call, and links a direct one.
  for (const bool DirectCall : {false, true}) {
    CAPTURE(DirectCall);
    const auto Pages = Allocate(Attempts * PAGE);
    const auto Runner = pthread_self();
    std::atomic<uint32_t> Started {};
    std::thread Sender([&] {
      for (uint32_t Last = 0;;) {
        const auto Current = Started.load();
        if (Current == Stop) {
          return;
        }
        if (Current != Last) {
          pthread_kill(Runner, SIGUSR1);
          Last = Current;
        }
      }
    });

    uint32_t Changed = 0;
    uint32_t Wrong = 0;
    for (uint32_t i = 1; i <= Attempts && Changed < WantedChanges; ++i) {
      const auto Function = Pages + (i - 1) * PAGE;
      CodeWriter Code {Function};
      // In bytes, because the disk cache can ignore larger constants when it compares code
      ++Constant;
      for (uint32_t Shift = 0; Shift < 32; Shift += 8) {
        Code.Add({0x83, 0xF2, static_cast<uint8_t>(Constant >> Shift)}); // xor edx, imm8
      }
      for (uint32_t j = 0; j < NumInstructions; ++j) {
        Code.Add({0x01, 0xCA}); // add edx, ecx
      }
      Entered.Function = Function;
      Entered.Value = Code.ReturnOne();
      Entered.Changed.store(0);
      Entered.Handled.store(0);

      const auto Caller = Code.Next;
      Code.Add({0x85, 0xC9, 0x74, 0x05, 0xE8}); // test ecx, ecx; je +5; call Function
      Code.AddValue(static_cast<int32_t>(Function - (Code.Next + 4)));
      Code.Add({0xC3}); // ret
      if (DirectCall) {
        // Only translates the caller
        Run(Caller, nullptr, nullptr, 0);
      }

      Started.store(i);
      const auto Result = Run(DirectCall ? Caller : Function, nullptr, nullptr, 1);
      while (!Entered.Handled.load()) { }
      if (Entered.Changed.load()) {
        ++Changed;
        Wrong += Result != 2;
      }
    }
    Started.store(Stop);
    Sender.join();

    CAPTURE(Changed);
    CHECK(Wrong == 0);
    // A real CPU translates nothing, so signals hardly ever arrive there in time.
    if (IsFEX()) {
      CHECK(Changed == WantedChanges);
    }
  }
}

TEST_CASE("SMC serialize: Handler for a fault in the middle of a copy") {
  // FEX finishes the copy in the old translation. The function that is called after it serializes, and has to return to the new one.
  const auto Function = Allocate(PAGE * 2);
  const auto Callee = Function + PAGE;
  CodeWriter CalleeCode {Callee};
  WriteCPUID(CalleeCode);
  CalleeCode.Add({0xC3}); // ret
  CodeWriter Code {Function};
  Code.Add({0xF3, 0xA4}); // rep movsb
  Code.Call(Callee);
  Fault.Value = Code.ReturnOne();

  // Half of the source is on the second page
  constexpr size_t Size = 256;
  const auto Data = Allocate(PAGE * 2);
  const auto Source = Data + PAGE - Size / 2;
  for (size_t i = 0; i < Size; ++i) {
    Source[i] = i;
  }
  Fault.Page = Data + PAGE;
  REQUIRE(mprotect(Fault.Page, PAGE, PROT_NONE) == 0);

  SignalHandler Guard(SIGSEGV, [](int, siginfo_t*, void*) {
    mprotect(Fault.Page, PAGE, PROT_READ | PROT_WRITE);
    Change(Fault.Value);
  });
  CHECK(Run(Function, Data, Source, Size) == 2);
  CHECK(memcmp(Data, Source, Size) == 0);
}
