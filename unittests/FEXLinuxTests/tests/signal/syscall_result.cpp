#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

// A signal that arrives during a syscall is handled at its end. The handler sees the result of the syscall and RIP after the instruction.
// If the syscall starts again after the handler, it sees the number of the syscall and RIP at the instruction.
// pthread_cancel in glibc and musl decides by this if it may still cancel a thread.

extern "C" const char SyscallInstruction[], SyscallEnd[];

#ifdef __x86_64__
constexpr int RegIP = REG_RIP, RegAX = REG_RAX;

__attribute__((naked, noinline)) long DoSyscall(long Number, long Arg1, long Arg2, long Arg3, long Arg4 = 0) {
  __asm volatile(R"(
    mov rax, rdi;
    mov rdi, rsi;
    mov rsi, rdx;
    mov rdx, rcx;
    mov r10, r8;
    .globl SyscallInstruction;
    SyscallInstruction:
    syscall;
    .globl SyscallEnd;
    SyscallEnd:
    ret;
  )");
}
#else
constexpr int RegIP = REG_EIP, RegAX = REG_EAX;

__attribute__((naked, noinline)) long DoSyscall(long Number, long Arg1, long Arg2, long Arg3, long Arg4 = 0) {
  __asm volatile(R"(
    push esi;
    push ebx;
    mov eax, dword ptr [esp + 12];
    mov ebx, dword ptr [esp + 16];
    mov ecx, dword ptr [esp + 20];
    mov edx, dword ptr [esp + 24];
    mov esi, dword ptr [esp + 28];
    .globl SyscallInstruction;
    SyscallInstruction:
    int 0x80;
    .globl SyscallEnd;
    SyscallEnd:
    pop ebx;
    pop esi;
    ret;
  )");
}
#endif

static const auto Start = reinterpret_cast<uintptr_t>(SyscallInstruction);
static const auto End = reinterpret_cast<uintptr_t>(SyscallEnd);

static volatile int Calls;
static volatile uintptr_t SeenIP;
static volatile long SeenAX;

// What the handler does
static volatile int WriteTo;
static volatile long NewResult;

static void SetTimer(int Milliseconds) {
  itimerval Timer {};
  Timer.it_value.tv_usec = Timer.it_interval.tv_usec = Milliseconds * 1000;
  setitimer(ITIMER_REAL, &Timer, nullptr);
}

static void Handler(int, siginfo_t*, void* Context) {
  auto& Registers = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  const auto IP = static_cast<uintptr_t>(Registers[RegIP]);
  if (IP < Start || IP > End) {
    // The timer was too early or too late, it comes again.
    return;
  }

  Calls = Calls + 1;
  SeenIP = IP;
  SeenAX = Registers[RegAX];

  if (WriteTo != -1) {
    SetTimer(0);
    [[maybe_unused]] const auto Result = write(WriteTo, "", 1);
  }
  if (NewResult != 0) {
    Registers[RegAX] = NewResult;
  }
}

static void SetHandler(int Signal, int Flags = 0) {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO | Flags;
  REQUIRE(sigaction(Signal, &Action, nullptr) == 0);

  Calls = 0;
  SeenIP = 0;
  SeenAX = 0;
  WriteTo = -1;
  NewResult = 0;
}

TEST_CASE("Signals: Signal to the own thread") {
  SetHandler(SIGUSR1);

  CHECK(DoSyscall(SYS_tgkill, getpid(), syscall(SYS_gettid), SIGUSR1) == 0);
  CHECK(Calls == 1);
  CHECK(SeenIP == End);
  CHECK(SeenAX == 0);
}

TEST_CASE("Signals: Signal that a syscall unblocks") {
  SetHandler(SIGUSR1);

  sigset_t Set;
  sigemptyset(&Set);
  sigaddset(&Set, SIGUSR1);
  REQUIRE(sigprocmask(SIG_BLOCK, &Set, nullptr) == 0);
  raise(SIGUSR1);

  // The kernel's mask has 8 bytes.
  CHECK(DoSyscall(SYS_rt_sigprocmask, SIG_UNBLOCK, reinterpret_cast<long>(&Set), 0, 8) == 0);
  CHECK(Calls == 1);
  CHECK(SeenIP == End);
  CHECK(SeenAX == 0);
}

TEST_CASE("Signals: Signal by a syscall that succeeds") {
  SetHandler(SIGIO);

  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  REQUIRE(fcntl(FDs[0], F_SETOWN, getpid()) == 0);
  REQUIRE(fcntl(FDs[0], F_SETFL, O_ASYNC) == 0);

  // Data in the pipe sends SIGIO.
  CHECK(DoSyscall(SYS_write, FDs[1], reinterpret_cast<long>("ab"), 2) == 2);
  CHECK(Calls == 1);
  CHECK(SeenIP == End);
  CHECK(SeenAX == 2);

  // The handler can change the result.
  char Buffer[2];
  REQUIRE(read(FDs[0], Buffer, sizeof(Buffer)) == 2);
  NewResult = 1234;
  CHECK(DoSyscall(SYS_write, FDs[1], reinterpret_cast<long>("ab"), 2) == 1234);
  CHECK(Calls == 2);
  CHECK(SeenAX == 2);

  signal(SIGIO, SIG_IGN);
  close(FDs[0]);
  close(FDs[1]);
}

TEST_CASE("Signals: Signal by a syscall that fails") {
  SetHandler(SIGPIPE);

  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  close(FDs[0]);

  CHECK(DoSyscall(SYS_write, FDs[1], reinterpret_cast<long>("ab"), 2) == -EPIPE);
  CHECK(Calls == 1);
  CHECK(SeenIP == End);
  CHECK(SeenAX == -EPIPE);

  close(FDs[1]);
}

TEST_CASE("Signals: Interrupted read") {
  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  char Byte;

  SetHandler(SIGALRM);
  SetTimer(20);
  CHECK(DoSyscall(SYS_read, FDs[0], reinterpret_cast<long>(&Byte), 1) == -EINTR);
  SetTimer(0);
  CHECK(Calls >= 1);
  CHECK(SeenIP == End);
  CHECK(SeenAX == -EINTR);

  // The handler writes the byte that the read then gets.
  SetHandler(SIGALRM, SA_RESTART);
  WriteTo = FDs[1];
  SetTimer(20);
  CHECK(DoSyscall(SYS_read, FDs[0], reinterpret_cast<long>(&Byte), 1) == 1);
  SetTimer(0);
  CHECK(Calls == 1);
  CHECK(SeenIP == Start);
  CHECK(SeenAX == SYS_read);

  close(FDs[0]);
  close(FDs[1]);
}

TEST_CASE("Signals: Interrupted syscalls that don't start again") {
  const timespec Time {.tv_sec = 100, .tv_nsec = 0};
  const struct {
    long Number, Arg1, Arg2, Arg3;
  } Syscalls[] = {
    {SYS_pause, 0, 0, 0},
    {SYS_poll, 0, 0, -1},
    {SYS_nanosleep, reinterpret_cast<long>(&Time), 0, 0},
  };

  for (const auto& Syscall : Syscalls) {
    CAPTURE(Syscall.Number);
    SetHandler(SIGALRM, SA_RESTART);
    SetTimer(20);
    CHECK(DoSyscall(Syscall.Number, Syscall.Arg1, Syscall.Arg2, Syscall.Arg3) == -EINTR);
    SetTimer(0);
    CHECK(Calls >= 1);
    CHECK(SeenIP == End);
    CHECK(SeenAX == -EINTR);
  }
}
