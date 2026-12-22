// A signal that arrives at the start of a loop, where the carry flag is live from the end of the loop.
// The handler has to see the right flag, and the loop has to go on with it, also if the handler changes a register.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <pthread.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
#if defined(__x86_64__)
constexpr int RegBX = REG_RBX;
constexpr int RegIP = REG_RIP;
#else
constexpr int RegBX = REG_EBX;
constexpr int RegIP = REG_EIP;
#endif

volatile uint32_t Done;
volatile uint32_t LoopHead;
bool ChangeRegister;
int AtLoopHead;
int WrongInFrame;

void Handler(int, siginfo_t*, void* Context) {
  auto& Regs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  if (static_cast<uint32_t>(Regs[RegIP]) == LoopHead) {
    ++AtLoopHead;
    WrongInFrame += !(Regs[REG_EFL] & 1);
  }
  if (ChangeRegister) {
    Regs[RegBX] ^= 1;
  }
  Done = 1;
}

struct Result {
  uint32_t WrongCarry;
  uint32_t BX;
};

Result Loop() {
  Result Res {};
  __asm volatile(
#if defined(__x86_64__)
    "lea rsi, [rip + 1f]\n"
#else
    "call 3f\n3: pop esi\nadd esi, offset 1f - 3b\n"
#endif
    R"(
    mov %[Head], esi
    xor esi, esi
    mov ebx, 0x10
    jmp 2f
  1:
    # Only reached with a set carry
    setnc dl
    movzx edx, dl
    or esi, edx
  2:
    mov ecx, %[Done]
    cmp ecx, 1
    sbb eax, eax
    add eax, 1
    je 1b
    xor eax, eax
    mov %[BX], ebx
  )"
    : "=&S"(Res.WrongCarry), [BX] "=m"(Res.BX), [Head] "=m"(LoopHead)
    : [Done] "m"(Done)
    : "eax", "ebx", "ecx", "edx", "cc", "memory");
  return Res;
}

void* Sender(void* Thread) {
  while (!LoopHead) {
    usleep(100);
  }
  usleep(1000);
  pthread_kill(*static_cast<pthread_t*>(Thread), SIGUSR1);
  return nullptr;
}

void Run(bool Change) {
  struct sigaction Act {};
  Act.sa_sigaction = Handler;
  Act.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGUSR1, &Act, nullptr) == 0);
  ChangeRegister = Change;
  AtLoopHead = WrongInFrame = 0;

  pthread_t Self = pthread_self();
  for (int i = 0; i < 20; ++i) {
    Done = 0;
    LoopHead = 0;
    pthread_t Thread;
    REQUIRE(pthread_create(&Thread, nullptr, Sender, &Self) == 0);
    const auto Res = Loop();
    pthread_join(Thread, nullptr);
    CHECK(Res.WrongCarry == 0);
    CHECK(Res.BX == (Change ? 0x11 : 0x10));
  }
  CHECK(WrongInFrame == 0);
}
} // namespace

TEST_CASE("A signal at the start of a loop keeps the carry") {
  Run(false);
}

TEST_CASE("A signal at the start of a loop whose handler changes a register keeps the carry") {
  Run(true);
}
