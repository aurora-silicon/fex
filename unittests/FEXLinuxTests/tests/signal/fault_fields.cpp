#include "invalid_util.h"

#include <catch2/catch_test_macros.hpp>

#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <optional>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef REG_RIP
#define REG_RIP REG_EIP
#endif

// What a signal handler gets to know about a fault. The runtimes of .NET and Mono decide by the address whether it was a null pointer, and
// Wine makes an access violation out of the trap number, the error code, and the address.

constexpr int TRAP_BP = 3;
constexpr int TRAP_UD = 6;
constexpr int TRAP_GP = 13;
constexpr int TRAP_PF = 14;

constexpr long PF_PROT = 1;
constexpr long PF_WRITE = 2;
constexpr long PF_USER = 4;
constexpr long PF_INSTR = 16;

struct Fault {
  int Signal;
  int Code;
  uintptr_t Address;
  uintptr_t IP;
  long TrapNo;
  long Error;
  uintptr_t CR2;
};

static volatile Fault LastFault {};
static sigjmp_buf LongJump {};

static void SaveFault(int Signal, siginfo_t* Info, void* Context) {
  const auto& MContext = static_cast<ucontext_t*>(Context)->uc_mcontext;
  LastFault.Signal = Signal;
  LastFault.Code = Info->si_code;
  LastFault.Address = reinterpret_cast<uintptr_t>(Info->si_addr);
  LastFault.IP = MContext.gregs[REG_RIP];
  LastFault.TrapNo = MContext.gregs[REG_TRAPNO];
  LastFault.Error = MContext.gregs[REG_ERR];
#ifdef __x86_64__
  LastFault.CR2 = MContext.gregs[REG_CR2];
#else
  LastFault.CR2 = MContext.cr2;
#endif
}

static void LeavingHandler(int Signal, siginfo_t* Info, void* Context) {
  SaveFault(Signal, Info, Context);
  siglongjmp(LongJump, 1);
}

static void SetHandlers() {
  struct sigaction Action {};
  Action.sa_sigaction = LeavingHandler;
  Action.sa_flags = SA_SIGINFO;
  for (int Signal : {SIGSEGV, SIGBUS, SIGILL, SIGTRAP}) {
    REQUIRE(sigaction(Signal, &Action, nullptr) == 0);
  }
  Action.sa_sigaction = SaveFault;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
}

template<typename T>
static Fault CatchFault(T Instruction) {
  LastFault.Signal = 0;
  if (sigsetjmp(LongJump, 1) == 0) {
    Instruction();
  }
  return Fault {LastFault.Signal, LastFault.Code, LastFault.Address, LastFault.IP, LastFault.TrapNo, LastFault.Error, LastFault.CR2};
}

static Fault Read(uintptr_t Address) {
  return CatchFault([=] { (void)*reinterpret_cast<volatile uint8_t*>(Address); });
}

static Fault Write(uintptr_t Address) {
  return CatchFault([=] { *reinterpret_cast<volatile uint8_t*>(Address) = 1; });
}

static Fault Call(uintptr_t Address) {
  return CatchFault([=] { reinterpret_cast<void (*)()>(Address)(); });
}

static void CheckPageFault(const Fault& Result, int Code, uintptr_t Address, long Error) {
  CHECK(Result.Signal == SIGSEGV);
  CHECK(Result.Code == Code);
  CHECK(Result.Address == Address);
  CHECK(Result.TrapNo == TRAP_PF);
  CHECK(Result.Error == Error);
  CHECK(Result.CR2 == Address);
}

// Linux has no address for these. CR2 is still the one of the page fault before.
static void CheckNoAddress(const Fault& Result, int Signal, int TrapNo, uintptr_t CR2) {
  CHECK(Result.Signal == Signal);
  CHECK(Result.Code == SI_KERNEL);
  CHECK(Result.Address == 0);
  CHECK(Result.TrapNo == TrapNo);
  CHECK(Result.Error == 0);
  CHECK(Result.CR2 == CR2);
}

struct Page {
  explicit Page(int Prot) {
    void* Ptr = mmap(nullptr, sysconf(_SC_PAGESIZE), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    // From now on there is memory behind it. A ret, in case a call works.
    *static_cast<volatile uint8_t*>(Ptr) = 0xc3;
    REQUIRE(mprotect(Ptr, sysconf(_SC_PAGESIZE), Prot) == 0);
    Address = reinterpret_cast<uintptr_t>(Ptr);
  }
  ~Page() {
    munmap(reinterpret_cast<void*>(Address), sysconf(_SC_PAGESIZE));
  }
  Page(const Page&) = delete;
  Page& operator=(const Page&) = delete;

  uintptr_t Address;
};

static uintptr_t UnmappedAddress() {
  Page Memory {PROT_READ};
  return Memory.Address + 0x123;
}

TEST_CASE("Signals: Page fault fields") {
  SetHandlers();

  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Read(Unmapped), SEGV_MAPERR, Unmapped, PF_USER);
  CheckPageFault(Write(Unmapped), SEGV_MAPERR, Unmapped, PF_USER | PF_WRITE);
  CheckPageFault(Call(Unmapped), SEGV_MAPERR, Unmapped, PF_USER | PF_INSTR);

  // For the CPU, a page with PROT_NONE isn't there.
  Page None {PROT_NONE};
  CheckPageFault(Read(None.Address + 8), SEGV_ACCERR, None.Address + 8, PF_USER);
  CheckPageFault(Call(None.Address), SEGV_ACCERR, None.Address, PF_USER | PF_INSTR);

  Page ReadOnly {PROT_READ};
  CheckPageFault(Write(ReadOnly.Address + 8), SEGV_ACCERR, ReadOnly.Address + 8, PF_USER | PF_WRITE | PF_PROT);
  CheckPageFault(Call(ReadOnly.Address), SEGV_ACCERR, ReadOnly.Address, PF_USER | PF_INSTR | PF_PROT);
}

TEST_CASE("Signals: Fields of faults without an address") {
  SetHandlers();

  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Read(Unmapped), SEGV_MAPERR, Unmapped, PF_USER);
  CheckNoAddress(CatchFault([] { __asm volatile("hlt"); }), SIGSEGV, TRAP_GP, Unmapped);
  CheckNoAddress(CatchFault([] { __asm volatile("int3"); }), SIGTRAP, TRAP_BP, Unmapped);
}

TEST_CASE("Signals: Fields of an undefined instruction") {
  SetHandlers();

  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Read(Unmapped), SEGV_MAPERR, Unmapped, PF_USER);

  const auto Check = [=](const Fault& Result) {
    CHECK(Result.Signal == SIGILL);
    CHECK(Result.Code == ILL_ILLOPN);
    CHECK(Result.Address == Result.IP);
    CHECK(Result.TrapNo == TRAP_UD);
    CHECK(Result.Error == 0);
    CHECK(Result.CR2 == Unmapped);
  };
  Check(CatchFault([] { __asm volatile("ud2"); }));
  // An opcode that doesn't exist
  Check(CatchFault([] { __asm volatile(".byte 0x0f, 0x04"); }));
  // mov cs, eax
  Check(CatchFault([] { __asm volatile(".byte 0x8e, 0xc8"); }));
}

TEST_CASE("Signals: Fields of the last fault") {
  SetHandlers();

  // Linux keeps these three in the thread. Another signal doesn't change them.
  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Write(Unmapped), SEGV_MAPERR, Unmapped, PF_USER | PF_WRITE);
  for (int Signal : {SIGUSR1, SIGSEGV}) {
    const auto Result = CatchFault([=] { raise(Signal); });
    CHECK(Result.Signal == Signal);
    CHECK(Result.Code == SI_TKILL);
    CHECK(Result.TrapNo == TRAP_PF);
    CHECK(Result.Error == (PF_USER | PF_WRITE));
    CHECK(Result.CR2 == Unmapped);
  }

  // Also not if it has the code of a fault. Crash handlers send such a signal again to get to the next handler.
  siginfo_t Info {};
  Info.si_signo = SIGSEGV;
  Info.si_code = SEGV_ACCERR;
  Info.si_addr = reinterpret_cast<void*>(0x1234);
  const auto Result = CatchFault([&] { syscall(SYS_rt_tgsigqueueinfo, getpid(), syscall(SYS_gettid), SIGSEGV, &Info); });
  CHECK(Result.Signal == SIGSEGV);
  CHECK(Result.Code == SEGV_ACCERR);
  CHECK(Result.Address == 0x1234);
  CHECK(Result.TrapNo == TRAP_PF);
  CHECK(Result.Error == (PF_USER | PF_WRITE));
  CHECK(Result.CR2 == Unmapped);
}

// Runs an instruction while the stack pointer has the given value.
static void RunOnStack(uintptr_t Stack, uintptr_t ReadFrom) {
#ifdef __x86_64__
#define RUN_ON_STACK(Instruction)                                                                                       \
  __asm volatile("mov rbx, rsp\n mov rsp, %[Stack]\n" Instruction "\n mov rsp, rbx" ::[Stack] "S"(Stack), "D"(ReadFrom) \
                 : "rax", "rbx", "memory")
#define READ_INSTRUCTION "mov al, byte ptr [rdi]"
#else
#define RUN_ON_STACK(Instruction)                                                                                       \
  __asm volatile("mov ebx, esp\n mov esp, %[Stack]\n" Instruction "\n mov esp, ebx" ::[Stack] "S"(Stack), "D"(ReadFrom) \
                 : "eax", "ebx", "memory")
#define READ_INSTRUCTION "mov al, byte ptr [edi]"
#endif
  if (ReadFrom) {
    RUN_ON_STACK(READ_INSTRUCTION);
  } else {
    RUN_ON_STACK("int3");
  }
#undef READ_INSTRUCTION
#undef RUN_ON_STACK
}

TEST_CASE("Signals: Fields of a fault without a place for its signal frame") {
  SetHandlers();

  alignas(16) static uint8_t AltStack[64 * 1024];
  stack_t Stack {};
  Stack.ss_sp = AltStack;
  Stack.ss_size = sizeof(AltStack);
  REQUIRE(sigaltstack(&Stack, nullptr) == 0);
  struct sigaction Action {};
  Action.sa_sigaction = LeavingHandler;
  Action.sa_flags = SA_SIGINFO | SA_ONSTACK;
  REQUIRE(sigaction(SIGSEGV, &Action, nullptr) == 0);

  const auto PageSize = sysconf(_SC_PAGESIZE);
  Page None {PROT_NONE};
  const auto NoStack = None.Address + PageSize;

  // Linux drops the signal and raises a SIGSEGV. That has the trap number, the error code, and CR2 of the fault.
  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Write(Unmapped), SEGV_MAPERR, Unmapped, PF_USER | PF_WRITE);
  CheckNoAddress(CatchFault([=] { RunOnStack(NoStack, 0); }), SIGSEGV, TRAP_BP, Unmapped);

  // Behind the end of a file, which is a SIGBUS
  const int File = memfd_create("empty", 0);
  REQUIRE(File != -1);
  void* Empty = mmap(nullptr, PageSize, PROT_READ, MAP_SHARED, File, 0);
  REQUIRE(Empty != MAP_FAILED);
  const auto Address = reinterpret_cast<uintptr_t>(Empty) + 8;
  const auto Result = CatchFault([=] { RunOnStack(NoStack, Address); });
  CHECK(Result.Signal == SIGSEGV);
  CHECK(Result.Code == SI_KERNEL);
  CHECK(Result.Address == 0);
  CHECK(Result.TrapNo == TRAP_PF);
  CHECK(Result.Error == PF_USER);
  CHECK(Result.CR2 == Address);
  munmap(Empty, PageSize);
  close(File);
}

#ifdef __x86_64__
TEST_CASE("Signals: Fields for an address that isn't canonical") {
  SetHandlers();

  const auto Unmapped = UnmappedAddress();
  CheckPageFault(Read(Unmapped), SEGV_MAPERR, Unmapped, PF_USER);

  // Bits 47 to 63 have to be the same. An ARM64 CPU ignores the upper eight of them, for it the last address is one without memory.
  for (uintptr_t Address : {0x4141'4141'4141'4141ULL, 0xdead'beef'dead'beefULL, 0x1200'0000'0000'0000ULL | Unmapped}) {
    CAPTURE(Address);
    CheckNoAddress(Read(Address), SIGSEGV, TRAP_GP, Unmapped);
    CheckNoAddress(Write(Address), SIGSEGV, TRAP_GP, Unmapped);
    CheckNoAddress(Call(Address), SIGSEGV, TRAP_GP, Unmapped);
  }

  // The kernel's addresses are canonical. Linux doesn't tell whether anything is there.
  constexpr uintptr_t Kernel = 0xffff'8000'0000'0000ULL;
  CheckPageFault(Read(Kernel), SEGV_MAPERR, Kernel, PF_USER | PF_PROT);
  CheckPageFault(Write(Kernel), SEGV_MAPERR, Kernel, PF_USER | PF_WRITE | PF_PROT);
}
#else
TEST_CASE("Signals: Page fault fields without SA_SIGINFO") {
  struct sigaction Action {};
  Action.sa_handler = reinterpret_cast<void (*)(int)>(CapturingHandler_non_realtime);
  REQUIRE(sigaction(SIGSEGV, &Action, nullptr) == 0);

  const auto Unmapped = UnmappedAddress();
  capturing_handler_skip = 2;
  __asm volatile("mov byte ptr [ecx], al" ::"c"(Unmapped) : "memory");

  REQUIRE(from_handler_32.has_value());
  CHECK(from_handler_32->signal == SIGSEGV);
  CHECK(from_handler_32->mctx.trapno == TRAP_PF);
  CHECK(from_handler_32->mctx.err == (PF_USER | PF_WRITE));
  CHECK(from_handler_32->mctx.cr2 == Unmapped);
}
#endif
