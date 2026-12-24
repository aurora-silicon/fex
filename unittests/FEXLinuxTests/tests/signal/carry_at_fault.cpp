#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <stdint.h>
#include <sys/mman.h>
#include <ucontext.h>

// The carry flag in the frame of a fault must be the one that the last instruction left, whichever instruction that was. What the handler
// writes there, and what it leaves there when it continues at another instruction, is what the code after the fault has to use.

#ifdef __x86_64__
#define REG_INDEX REG_RIP
#define SI "rsi"
#else
#define REG_INDEX REG_EIP
#define SI "esi"
#endif

enum class Action { Return, SetCarry, ClearCarry, Skip };

static constexpr size_t PageSize = 4096;
static constexpr greg_t CF = 1;
static uint8_t* Page;
static volatile Action HandlerAction;
static volatile int Faults;
static volatile bool CarryAtFault;

static void Handler(int, siginfo_t*, void* Context) {
  greg_t* Registers = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  ++Faults;
  CarryAtFault = Registers[REG_EFL] & CF;
  switch (HandlerAction) {
  case Action::Return: break;
  case Action::SetCarry: Registers[REG_EFL] |= CF; break;
  case Action::ClearCarry: Registers[REG_EFL] &= ~CF; break;
  // The instructions that fault have two bytes.
  case Action::Skip: Registers[REG_INDEX] += 2; return;
  }
  mprotect(Page, PageSize, PROT_READ | PROT_WRITE);
}

static void ProtectPage() {
  mprotect(Page, PageSize, PROT_READ | PROT_WRITE);
  *reinterpret_cast<uint32_t*>(Page) = 5;
  Faults = 0;
  REQUIRE(mprotect(Page, PageSize, PROT_NONE) == 0);
}

// Runs Code with EAX = 5 and ECX = 0, and then Access, which has to use Page in ESI. Returns the carry flag after that.
#define RUN(Code, Access)                                                              \
  []() __attribute__((noinline)) {                                                     \
    void* Address = Page;                                                              \
    uint32_t Value = 5, Result = 0;                                                    \
    ProtectPage();                                                                     \
    __asm volatile("xor ecx, ecx;" Code Access "mov edx, 0; adc edx, 0;"               \
                   : "+a"(Value), "=d"(Result), "+S"(Address)::"ecx", "cc", "memory"); \
    CHECK(Faults == 1);                                                                \
    return Result;                                                                     \
  }()

#define CHECK_CARRY(Expected, Code)                                                       \
  do {                                                                                    \
    INFO(Code);                                                                           \
    HandlerAction = Action::Return;                                                       \
    CHECK(RUN(Code, "mov ecx, [" SI "];") == Expected);                                   \
    CHECK(CarryAtFault == Expected);                                                      \
    HandlerAction = Action::SetCarry;                                                     \
    CHECK(RUN(Code, "mov ecx, [" SI "];") == 1);                                          \
    CHECK(CarryAtFault == Expected);                                                      \
    HandlerAction = Action::ClearCarry;                                                   \
    CHECK(RUN(Code, "mov [" SI "], ecx;") == 0);                                          \
    CHECK(CarryAtFault == Expected);                                                      \
    HandlerAction = Action::Skip;                                                         \
    CHECK(RUN(Code, "mov ecx, [" SI "];") == Expected);                                   \
    CHECK(CarryAtFault == Expected);                                                      \
    /* ADC uses the carry that it changes. -6 + 5 has a carry if there was one before. */ \
    HandlerAction = Action::Return;                                                       \
    CHECK(RUN(Code "mov ecx, -6;", "adc ecx, [" SI "];") == Expected);                    \
    CHECK(CarryAtFault == Expected);                                                      \
    HandlerAction = Action::SetCarry;                                                     \
    CHECK(RUN(Code "mov ecx, -6;", "adc ecx, [" SI "];") == 1);                           \
    CHECK(CarryAtFault == Expected);                                                      \
  } while (0)

// Nothing reads the carry of Code, so it isn't calculated. It's the same as the one before, and that is what the handler has to see.
#define CHECK_UNREAD_CARRY(Expected, Before, Code)                                                \
  do {                                                                                            \
    INFO(Before Code);                                                                            \
    HandlerAction = Action::Return;                                                               \
    CHECK(RUN(Before "setc dl;" Code, "mov ecx, [" SI "]; xor ecx, ecx;") == 0);                  \
    CHECK(CarryAtFault == Expected);                                                              \
    CHECK(RUN(Before "setc dl;" Code "nop;", "mov [" SI "], ecx; mov ecx, 1; cmp ecx, 2;") == 1); \
    CHECK(CarryAtFault == Expected);                                                              \
  } while (0)

TEST_CASE("Signals: carry flag in the frame of a fault") {
  void* Pages = mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Pages != MAP_FAILED);
  Page = static_cast<uint8_t*>(Pages);

  struct sigaction act {};
  act.sa_sigaction = Handler;
  act.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &act, nullptr);

  CHECK_CARRY(1, "add eax, -1;");
  CHECK_CARRY(0, "add eax, 1;");
  CHECK_CARRY(1, "sub eax, 6;");
  CHECK_CARRY(0, "sub eax, 5;");
  CHECK_CARRY(1, "neg eax;");
  CHECK_CARRY(0, "test eax, eax;");
  CHECK_CARRY(1, "stc;");
  CHECK_CARRY(0, "clc;");
  CHECK_CARRY(1, "bt eax, 0;");
  CHECK_CARRY(0, "bt eax, 1;");
  CHECK_CARRY(1, "shr eax, 1;");
  CHECK_CARRY(0, "shl eax, 1;");
  CHECK_CARRY(1, "stc; inc eax;");
  CHECK_CARRY(1, "add eax, -1; adc eax, -1;");
  CHECK_CARRY(0, "add eax, -1; cmc;");

  CHECK_UNREAD_CARRY(1, "cmp ecx, 1;", "add eax, -1;");
  CHECK_UNREAD_CARRY(0, "cmp ecx, 0;", "add eax, 1;");
  CHECK_UNREAD_CARRY(0, "cmp ecx, 0;", "and eax, 4;");
  CHECK_UNREAD_CARRY(0, "cmp ecx, 0;", "test al, al;");
  // The carry of the first ADD is read and stays, whether it was read before or after the fault.
  CHECK_UNREAD_CARRY(1, "add eax, -1;", "");
  CHECK_UNREAD_CARRY(0, "add eax, 1;", "");

  munmap(Pages, PageSize);
}
