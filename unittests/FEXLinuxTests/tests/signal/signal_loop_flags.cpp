// A signal that arrives at the start of a loop, where the flags of the compare at the end of the loop are live.
// The handler has to see the right flags, and the loop has to go on with them, also if the handler changes a register.

#include <catch2/catch_test_macros.hpp>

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

constexpr uint32_t CF = 1U << 0, ZF = 1U << 6;

volatile uint32_t Done;
volatile uint32_t LoopHead;
bool ChangeRegister;
int WrongInFrame;

void Handler(int, siginfo_t*, void* Context) {
  auto& Regs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  if (static_cast<uint32_t>(Regs[RegIP]) == LoopHead) {
    // The loop overwrites the other flags before it reads them.
    WrongInFrame += (Regs[REG_EFL] & (CF | ZF)) != ZF;
  }
  if (ChangeRegister) {
    Regs[RegBX] ^= 1;
  }
  Done = 1;
}

struct Result {
  uint32_t WrongFlags;
  uint32_t BX;
};

#if defined(__x86_64__)
#define LOAD_LOOP_HEAD "lea rsi, [rip + 4f]\n"
#else
#define LOAD_LOOP_HEAD "call 3f\n.long 4f - .\n3: pop esi\nadd esi, dword ptr [esi]\n"
#endif

// The start of the loop is only reached if ECX is zero. The flags before the compare are others.
#define LOOP(Name, Compare)                                                          \
  Result Name() {                                                                    \
    Result Res {};                                                                   \
    __asm volatile(LOAD_LOOP_HEAD "mov %[Head], esi\n"                               \
                                  "xor esi, esi\n"                                   \
                                  "mov ebx, 0x10\n"                                  \
                                  "jmp 2f\n"                                         \
                                  "4:\n"                                             \
                                  "setne dl\n"                                       \
                                  "setc dh\n"                                        \
                                  "or dl, dh\n"                                      \
                                  "movzx edx, dl\n"                                  \
                                  "or esi, edx\n"                                    \
                                  "2:\n"                                             \
                                  "mov ecx, %[Done]\n"                               \
                                  "cmp ebx, 5\n"                                     \
                                  "setb al\n" Compare "\n"                           \
                                  "je 4b\n"                                          \
                                  "xor eax, eax\n"                                   \
                                  "mov %[BX], ebx\n"                                 \
                   : "=&S"(Res.WrongFlags), [BX] "=m"(Res.BX), [Head] "=m"(LoopHead) \
                   : [Done] "m"(Done)                                                \
                   : "eax", "ebx", "ecx", "edx", "cc", "memory");                    \
    return Res;                                                                      \
  }

LOOP(LoopTest, "test ecx, ecx")
LOOP(LoopCompare, "cmp ecx, 0")
LOOP(LoopCompareByte, "cmp cl, 0")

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
  WrongInFrame = 0;

  pthread_t Self = pthread_self();
  for (auto Loop : {LoopTest, LoopCompare, LoopCompareByte}) {
    for (int i = 0; i < 10; ++i) {
      Done = 0;
      LoopHead = 0;
      pthread_t Thread;
      REQUIRE(pthread_create(&Thread, nullptr, Sender, &Self) == 0);
      const auto Res = Loop();
      pthread_join(Thread, nullptr);
      CHECK(Res.WrongFlags == 0);
      CHECK(Res.BX == (Change ? 0x11 : 0x10));
    }
  }
  CHECK(WrongInFrame == 0);
}
} // namespace

TEST_CASE("A signal at the start of a loop keeps the flags") {
  Run(false);
}

TEST_CASE("A signal at the start of a loop whose handler changes a register keeps the flags") {
  Run(true);
}
