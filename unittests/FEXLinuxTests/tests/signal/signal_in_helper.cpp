// A signal that arrives while the emulator runs a helper function for a slow instruction, like an 80-bit x87 operation or a string
// compare. A garbage collector that suspends threads with a signal reads the registers of the interrupted code from the signal frame,
// so they have to be right there: all of them from the same instruction boundary, and that has to be the one that RIP points to. Changes
// that the handler makes to them have to arrive in the interrupted code.
//
// The loops here change every register in every iteration, so values from an earlier point are noticed.

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <iterator>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
#if defined(__x86_64__)
constexpr int RegIP = REG_RIP;
constexpr int RegSP = REG_RSP;
constexpr int GPRs[] = {REG_RAX, REG_RBX, REG_RCX, REG_RDX, REG_RSI, REG_RDI, REG_RBP, REG_R8,
                        REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
constexpr size_t NumXMMs = 15;
constexpr uintptr_t GPRBase = 0x5AA5'0000'0000'0000;
// Bytes per `add GPR, 1` and per `psubd XMM, XMM`
constexpr size_t AddSize = 4;
constexpr size_t SubSize = 5;
#else
constexpr int RegIP = REG_EIP;
constexpr int RegSP = REG_ESP;
constexpr int GPRs[] = {REG_EAX, REG_EBX, REG_ECX, REG_EDX, REG_ESI, REG_EDI, REG_EBP};
constexpr size_t NumXMMs = 7;
constexpr uintptr_t GPRBase = 0;
constexpr size_t AddSize = 3;
constexpr size_t SubSize = 4;
#endif
constexpr size_t IndexCX = 2;

// What the handler adds to every register
constexpr uint32_t Change = 0x100;
constexpr int WantedSignals = 2000;
constexpr int MaxTries = 100000;

// The loops use the stack pointer to address this, every other register holds a value that is checked.
struct LoopState {
  // The iteration, stored before the slow instruction and again after it
  volatile uint32_t Before;
  volatile uint32_t After;
  volatile uint32_t Iterations;
  volatile uint32_t Stop;
  volatile uint32_t InLoop;
  float Half;
  uint64_t Saved[7];
  // Values at the start and at the end of the loop
  alignas(128) uint64_t GPR[16];
  uint32_t XMM[16][4];
};
static_assert(offsetof(LoopState, After) == 4 && offsetof(LoopState, Iterations) == 8 && offsetof(LoopState, Stop) == 12);
static_assert(offsetof(LoopState, InLoop) == 16 && offsetof(LoopState, Half) == 20 && offsetof(LoopState, Saved) == 24);
static_assert(offsetof(LoopState, GPR) == 128 && offsetof(LoopState, XMM) == 256);

// The signal frames go below the state.
struct {
  alignas(128) uint8_t SignalFrames[256 * 1024];
  LoopState State;
} Stack;
LoopState& State = Stack.State;

// Addresses in a loop
struct LoopCode {
  uintptr_t Head;     // Registers are incremented from here on
  uintptr_t Stored;   // `Before` is stored
  uintptr_t Helped;   // The slow instruction is done
  uintptr_t Reloaded; // CX has its value again
  uintptr_t Done;     // `After` is stored
  uintptr_t End;
};

LoopCode Code;
bool ChangeRegisters;
volatile int Signals;
volatile int Received; // Like Signals, but also outside of the loops
int Errors;
uint32_t Changed;

constexpr int ERROR_RIP = 1;
constexpr int ERROR_SP = 2;
constexpr int ERROR_GPR = 4;
constexpr int ERROR_XMM = 8;
constexpr int ERROR_AT_END = 16;
constexpr int ERROR_TOO_FEW_SIGNALS = 32;

uint32_t* FrameXMMs(mcontext_t& MContext) {
#if defined(__x86_64__)
  return MContext.fpregs->_xmm[0].element;
#else
  // Behind the FSAVE format is one in the FXSAVE format, which has the XMM registers.
  return reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(MContext.fpregs) + 112 + 160);
#endif
}

uintptr_t ExpectedGPR(size_t i, uint32_t Iteration) {
  return GPRBase + (i << 24) + Iteration;
}

uint32_t ExpectedXMM(size_t i, size_t Element, uint32_t Iteration) {
  return i == NumXMMs ? ~0U : ((i * 4 + Element) << 24) + Iteration;
}

void Handler(int, siginfo_t*, void* Context) {
  Received = Received + 1;
  if (!State.InLoop) {
    return;
  }
  Signals = Signals + 1;
  if (Signals >= WantedSignals) {
    State.Stop = 1;
  }

  auto& MContext = static_cast<ucontext_t*>(Context)->uc_mcontext;
  auto& Regs = MContext.gregs;
  auto* XMMs = FrameXMMs(MContext);
  const uintptr_t RIP = Regs[RegIP];
  const uint32_t Iteration = State.Before;

  // The stores that were done have to match RIP.
  const bool InHelper = RIP >= Code.Stored && RIP < Code.Done;
  if (RIP < Code.Head || RIP > Code.End || State.After != Iteration - InHelper) {
    Errors |= ERROR_RIP;
    return;
  }

  if (static_cast<uintptr_t>(Regs[RegSP]) != reinterpret_cast<uintptr_t>(&State)) {
    Errors |= ERROR_SP;
  }

  const auto IterationAt = [&](uintptr_t Incremented) {
    return Iteration + (RIP < Code.Stored && RIP >= Incremented);
  };
  const bool HasResult = RIP >= Code.Helped && RIP < Code.Reloaded;
  uintptr_t Incremented = Code.Head;
  for (size_t i = 0; i < std::size(GPRs); ++i) {
    Incremented += AddSize;
    const uintptr_t Expected = i == IndexCX && HasResult ? 0 : ExpectedGPR(i, IterationAt(Incremented));
    if (static_cast<uintptr_t>(Regs[GPRs[i]]) != Expected) {
      Errors |= ERROR_GPR;
    }
  }

  for (size_t i = 0; i <= NumXMMs; ++i) {
    Incremented += SubSize;
    for (size_t Element = 0; Element < 4; ++Element) {
      if (XMMs[i * 4 + Element] != ExpectedXMM(i, Element, IterationAt(Incremented))) {
        Errors |= ERROR_XMM;
      }
    }
  }

  if (ChangeRegisters) {
    // Looks as if the loop was some iterations further.
    for (size_t i = 0; i < std::size(GPRs); ++i) {
      if (i != IndexCX || !HasResult) {
        Regs[GPRs[i]] += Change;
      }
    }
    for (size_t i = 0; i < NumXMMs * 4; ++i) {
      XMMs[i] += Change;
    }
    State.Before = Iteration + Change;
    State.After = State.After + Change;
    Changed += Change;
  }
}

#if defined(__x86_64__)
#define SP "rsp"
#define ALL_GPRS "rax, rbx, rcx, rdx, rsi, rdi, rbp, r8, r9, r10, r11, r12, r13, r14, r15"
#define ALL_XMMS "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14"
#define MINUS_ONE "xmm15"
#define CX_FROM_AX "lea rcx, [rax + 0x2000000]"
#define SAVE_REGS                               \
  "mov [rax + 24], rsp\n mov [rax + 32], rbp\n" \
  "mov [rax + 40], rbx\n mov [rax + 48], r12\n" \
  "mov [rax + 56], r13\n mov [rax + 64], r14\n" \
  "mov [rax + 72], r15\n mov rsp, rax\n"        \
  ".irp i, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15\n movaps xmm\\i, [rsp + 256 + 16 * \\i]\n .endr\n"
#define RESTORE_REGS                            \
  "mov rbp, [rsp + 32]\n mov rbx, [rsp + 40]\n" \
  "mov r12, [rsp + 48]\n mov r13, [rsp + 56]\n" \
  "mov r14, [rsp + 64]\n mov r15, [rsp + 72]\n" \
  "mov rsp, [rsp + 24]\n"
#define CLOBBERS                                                                                                                        \
  "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", \
    "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory"
#else
#define SP "esp"
#define ALL_GPRS "eax, ebx, ecx, edx, esi, edi, ebp"
#define ALL_XMMS "0, 1, 2, 3, 4, 5, 6"
#define MINUS_ONE "xmm7"
#define CX_FROM_AX "lea ecx, [eax + 0x2000000]"
#define SAVE_REGS                               \
  "mov [eax + 24], esp\n mov [eax + 32], ebp\n" \
  "mov [eax + 40], ebx\n mov esp, eax\n"        \
  ".irp i, 0, 1, 2, 3, 4, 5, 6, 7\n movaps xmm\\i, [esp + 256 + 16 * \\i]\n .endr\n"
#define RESTORE_REGS "mov ebp, [esp + 32]\n mov ebx, [esp + 40]\n mov esp, [esp + 24]\n"
#define CLOBBERS "ecx", "edx", "esi", "edi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory"
#endif

#define LABEL(Name) ".globl " Name "\n" Name ":\n"

// Runs SlowInstruction in a loop. In between, `add` increments the GPRs, and subtracting -1 the XMM elements.
// clang-format off
#define DEFINE_LOOP(Name, SlowInstruction, Reload)                                                                 \
  extern "C" const char Name##Head[], Name##Stored[], Name##Helped[], Name##Reloaded[], Name##Done[], Name##End[]; \
  __attribute__((noinline)) void Name() {                                                                          \
    LoopState* Pointer = &State;                                                                                   \
    __asm volatile(                                                                                                \
      SAVE_REGS                                                                                                    \
      "fld dword ptr [" SP " + 20]\n"                                                                              \
      ".set Slot, 128\n"                                                                                           \
      ".irp Reg, " ALL_GPRS "\n mov \\Reg, [" SP " + Slot]\n .set Slot, Slot + 8\n .endr\n"                        \
      "mov dword ptr [" SP " + 16], 1\n"                                                                           \
      LABEL(#Name "Head")                                                                                          \
      ".irp Reg, " ALL_GPRS "\n add \\Reg, 1\n .endr\n"                                                            \
      ".irp i, " ALL_XMMS "\n psubd xmm\\i, " MINUS_ONE "\n .endr\n"                                               \
      "mov [" SP "], eax\n"                                                                                        \
      LABEL(#Name "Stored")                                                                                        \
      SlowInstruction "\n"                                                                                         \
      LABEL(#Name "Helped")                                                                                        \
      Reload "\n"                                                                                                  \
      LABEL(#Name "Reloaded")                                                                                      \
      "mov [" SP " + 4], eax\n"                                                                                    \
      LABEL(#Name "Done")                                                                                          \
      "add dword ptr [" SP " + 8], 1\n"                                                                            \
      "cmp dword ptr [" SP " + 12], 0\n"                                                                           \
      "je " #Name "Head\n"                                                                                         \
      LABEL(#Name "End")                                                                                           \
      "mov dword ptr [" SP " + 16], 0\n"                                                                           \
      ".set Slot, 128\n"                                                                                           \
      ".irp Reg, " ALL_GPRS "\n mov [" SP " + Slot], \\Reg\n .set Slot, Slot + 8\n .endr\n"                        \
      ".irp i, " ALL_XMMS "\n movaps [" SP " + 256 + 16 * \\i], xmm\\i\n .endr\n"                                  \
      "fstp st(0)\n"                                                                                               \
      RESTORE_REGS                                                                                                 \
      : "+a"(Pointer) : : CLOBBERS);                                                                               \
  }                                                                                                                \
  const LoopCode Name##Code {                                                                                      \
    reinterpret_cast<uintptr_t>(Name##Head),   reinterpret_cast<uintptr_t>(Name##Stored),                          \
    reinterpret_cast<uintptr_t>(Name##Helped), reinterpret_cast<uintptr_t>(Name##Reloaded),                        \
    reinterpret_cast<uintptr_t>(Name##Done),   reinterpret_cast<uintptr_t>(Name##End),                             \
  };
// clang-format on

DEFINE_LOOP(X87Loop, "fld st(0)\n fsin\n fstp st(0)", "")
// All bytes match, so the index in ECX is 0. Then ECX gets its value from EAX.
DEFINE_LOOP(StringLoop, "pcmpistri " MINUS_ONE ", " MINUS_ONE ", 0", CX_FROM_AX)

void Prepare(const LoopCode& Addresses, bool Change) {
  // Handler takes from the address which registers are incremented.
  REQUIRE(Addresses.Stored - Addresses.Head == std::size(GPRs) * AddSize + NumXMMs * SubSize + 3);

  Code = Addresses;
  ChangeRegisters = Change;
  Signals = 0;
  Errors = 0;
  Changed = 0;
  memset(&State, 0, sizeof(State));
  State.Half = 0.5f;
  for (size_t i = 0; i < std::size(GPRs); ++i) {
    State.GPR[i] = ExpectedGPR(i, 0);
  }
  for (size_t i = 0; i <= NumXMMs; ++i) {
    for (size_t Element = 0; Element < 4; ++Element) {
      State.XMM[i][Element] = ExpectedXMM(i, Element, 0);
    }
  }

  struct sigaction Act {};
  Act.sa_sigaction = Handler;
  Act.sa_flags = SA_SIGINFO | SA_RESTART;
  REQUIRE(sigaction(SIGUSR1, &Act, nullptr) == 0);
}

// What the handler and the loop have found, as ERROR_*
int AllErrors() {
  int Result = Errors;
  // The loop has to have seen every change.
  const uint32_t Iteration = State.Iterations + Changed;
  if (State.Before != Iteration || State.After != Iteration) {
    Result |= ERROR_AT_END;
  }
  for (size_t i = 0; i < std::size(GPRs); ++i) {
    if (static_cast<uintptr_t>(State.GPR[i]) != ExpectedGPR(i, Iteration)) {
      Result |= ERROR_AT_END;
    }
  }
  for (size_t i = 0; i < NumXMMs; ++i) {
    for (size_t Element = 0; Element < 4; ++Element) {
      if (State.XMM[i][Element] != ExpectedXMM(i, Element, Iteration)) {
        Result |= ERROR_AT_END;
      }
    }
  }
  // Without signals in the loop the test shows nothing.
  return Signals < WantedSignals ? Result | ERROR_TOO_FEW_SIGNALS : Result;
}

void* Sender(void* Tid) {
  for (int i = 0; i < MaxTries && !State.Stop; ++i) {
    ::syscall(SYS_tgkill, ::getpid(), *static_cast<pid_t*>(Tid), SIGUSR1);
    usleep(20);
  }
  State.Stop = 1;
  return nullptr;
}

void Run(void (*Loop)(), const LoopCode& Addresses, bool Change) {
  Prepare(Addresses, Change);

  pid_t Tid = ::syscall(SYS_gettid);
  pthread_t Thread;
  REQUIRE(pthread_create(&Thread, nullptr, Sender, &Tid) == 0);
  Loop();
  pthread_join(Thread, nullptr);
  CHECK(AllErrors() == 0);
}

// The child runs the loop before its first syscall.
void RunInChild(void (*Loop)(), const LoopCode& Addresses, bool Change) {
  Prepare(Addresses, Change);

  // CLONE_IO makes no difference for the test, but not every emulator handles a clone with it like a fork.
  const pid_t Child = ::syscall(SYS_clone, CLONE_IO | SIGCHLD, 0, 0, 0, 0);
  if (Child == 0) {
    Loop();
    _exit(AllErrors());
  }
  REQUIRE(Child > 0);

  int Status {};
  pid_t Exited {};
  for (int i = 0; i < MaxTries && Exited == 0; ++i) {
    kill(Child, SIGUSR1);
    usleep(20);
    Exited = waitpid(Child, &Status, WNOHANG);
  }
  if (Exited == 0) {
    kill(Child, SIGKILL);
    Exited = waitpid(Child, &Status, 0);
  }
  REQUIRE(Exited == Child);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);
}

void Spin(int64_t Nanoseconds) {
  const auto Now = [] {
    timespec Time {};
    clock_gettime(CLOCK_MONOTONIC, &Time);
    return Time.tv_sec * 1'000'000'000LL + Time.tv_nsec;
  };
  const int64_t End = Now() + Nanoseconds;
  while (Now() < End) {
  }
}
} // namespace

TEST_CASE("Signal in an x87 instruction: the handler sees the registers") {
  Run(X87Loop, X87LoopCode, false);
}

TEST_CASE("Signal in an x87 instruction: the program sees the handler's changes") {
  Run(X87Loop, X87LoopCode, true);
}

TEST_CASE("Signal in a string compare: the handler sees the registers") {
  Run(StringLoop, StringLoopCode, false);
}

TEST_CASE("Signal in a string compare: the program sees the handler's changes") {
  Run(StringLoop, StringLoopCode, true);
}

TEST_CASE("Signal in a cloned process before its first syscall: the handler sees the registers") {
  RunInChild(X87Loop, X87LoopCode, false);
}

TEST_CASE("Signal in a cloned process before its first syscall: the program sees the handler's changes") {
  RunInChild(X87Loop, X87LoopCode, true);
}

// The emulator can have a signal wait and block it on the host meanwhile. If it stays blocked in a new process, that never gets this signal
// again. The signal mask that the process can read doesn't have to show that, so it sends itself one.
TEST_CASE("Signal while a cloned process starts: it isn't blocked afterwards") {
  constexpr int Children = 500;
  Prepare(X87LoopCode, false);

  int Blocked = 0;
  int Failed = 0;
  for (int i = 0; i < Children; ++i) {
    const pid_t Child = ::syscall(SYS_clone, CLONE_IO | SIGCHLD, 0, 0, 0, 0);
    if (Child == 0) {
      const int Before = Received;
      ::syscall(SYS_tgkill, ::getpid(), ::syscall(SYS_gettid), SIGUSR1);
      _exit(Received == Before);
    }
    REQUIRE(Child > 0);

    int Status {};
    pid_t Exited {};
    for (int j = 0; j < 1000 && Exited == 0; ++j) {
      kill(Child, SIGUSR1);
      // Leaves the child time to get on, and hits it at another point each time.
      Spin(20'000 + (i + j) * 7919 % 80'000);
      Exited = waitpid(Child, &Status, WNOHANG);
    }
    if (Exited == 0) {
      Exited = waitpid(Child, &Status, 0);
    }
    REQUIRE(Exited == Child);
    if (!WIFEXITED(Status)) {
      ++Failed;
    } else if (WEXITSTATUS(Status) != 0) {
      ++Blocked;
    }
  }
  CHECK(Failed == 0);
  CHECK(Blocked == 0);
}
