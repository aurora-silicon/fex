#include <catch2/catch_test_macros.hpp>

#include <initializer_list>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

// FEX may do the stack accesses of two instructions with one. If only the second one faults, the signal handler must see the first
// instruction done, and what it changes must count.

#ifdef __x86_64__
#define A "rax"
#define C "rcx"
#define D "rdx"
#define SI "rsi"
#define DI "rdi"
#define SP "rsp"
#define WORD "8"
#define PUSHF "pushfq"
static constexpr int IndexA = REG_RAX, IndexC = REG_RCX, IndexD = REG_RDX, IndexSP = REG_RSP, IndexIP = REG_RIP;
#else
#define A "eax"
#define C "ecx"
#define D "edx"
#define SI "esi"
#define DI "edi"
#define SP "esp"
#define WORD "4"
// Clang reads "pushf" as the 16-bit form here.
#define PUSHF "pushfd"
static constexpr int IndexA = REG_EAX, IndexC = REG_ECX, IndexD = REG_EDX, IndexSP = REG_ESP, IndexIP = REG_EIP;
#endif

using Word = uintptr_t;
static constexpr size_t PageSize = 4096;
static constexpr Word TRAP_PF = 14;
// The bits of the error code. For the CPU, a page with PROT_NONE isn't there, so the one for the protection is never set here.
static constexpr Word PF_WRITE = 2, PF_USER = 4;
// Three pages. The code has its stack pointer in the second one, and the others fault once.
static uint8_t* Pages;

struct SeenState {
  int Faults;
  uintptr_t IP;
  uintptr_t Address;
  uintptr_t Stack;
  Word RegA, RegC, RegD;
  Word TrapNo, Error;
  uintptr_t CR2;
};
static SeenState Seen;
static void (*Change)(greg_t* Regs);
static uint8_t AltStack[64 * 1024];

static void Handler(int, siginfo_t* Info, void* Context) {
  auto& MContext = static_cast<ucontext_t*>(Context)->uc_mcontext;
  auto* Regs = MContext.gregs;
  Seen = {
    .Faults = Seen.Faults + 1,
    .IP = static_cast<uintptr_t>(Regs[IndexIP]),
    .Address = reinterpret_cast<uintptr_t>(Info->si_addr),
    .Stack = static_cast<uintptr_t>(Regs[IndexSP]),
    .RegA = static_cast<Word>(Regs[IndexA]),
    .RegC = static_cast<Word>(Regs[IndexC]),
    .RegD = static_cast<Word>(Regs[IndexD]),
    .TrapNo = static_cast<Word>(Regs[REG_TRAPNO]),
    .Error = static_cast<Word>(Regs[REG_ERR]),
#ifdef __x86_64__
    .CR2 = static_cast<uintptr_t>(Regs[REG_CR2]),
#else
    .CR2 = static_cast<uintptr_t>(MContext.cr2),
#endif
  };
  if (Seen.Faults > 1) {
    _exit(1);
  }
  mprotect(Pages, 3 * PageSize, PROT_READ | PROT_WRITE);
  if (Change) {
    Change(Regs);
  }
}

static void SkipUD2(int, siginfo_t*, void* Context) {
  static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[IndexIP] += 2;
}

// A function that sets the stack pointer to SI and runs the code in a block of its own.
#define FUNCTION(Name, Code)                                                                                                          \
  extern "C" const uint8_t Name[];                                                                                                    \
  __asm(".text; .globl " #Name "; .hidden " #Name "; " #Name ": mov " DI ", " SP "; mov " SP ", " SI "; jmp 1f; 1: " Code "; mov " SP \
        ", " DI "; ret;")
// The same with labels for two instructions
#define PAIR(Name, Before, First, Second, After)                                                                       \
  extern "C" const uint8_t Name##_first[], Name##_second[];                                                            \
  FUNCTION(Name, Before "; .globl " #Name "_first; .hidden " #Name "_first; " #Name "_first: " First "; .globl " #Name \
                        "_second; .hidden " #Name "_second; " #Name "_second: " Second "; " After)

struct Result {
  Word RegA, RegC, RegD;
};

static Result Run(const uint8_t* Function, uint8_t* Stack, void (*Change_)(greg_t*) = nullptr, Word Error = PF_USER | PF_WRITE) {
  mprotect(Pages, PageSize, PROT_NONE);
  mprotect(Pages + 2 * PageSize, PageSize, PROT_NONE);
  Change = Change_;
  Seen = {};
  Result R {0x1111, 0x2222, 0x3333};
  // The cmp sets PF, for the pairs that change it.
  __asm volatile("sub " SP ", 128; cmp eax, eax; call " DI "; add " SP ", 128;"
                 : "+a"(R.RegA), "+c"(R.RegC), "+d"(R.RegD), "+S"(Stack), "+D"(Function)
                 :
                 : "cc", "memory", "mm0", "st", "xmm0");
  CHECK(Seen.Faults == 1);
  CHECK(Seen.TrapNo == TRAP_PF);
  CHECK(Seen.Error == Error);
  CHECK(Seen.CR2 == Seen.Address);
  return R;
}

static void Setup() {
  Pages = static_cast<uint8_t*>(mmap(nullptr, 3 * PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Pages != MAP_FAILED);

  stack_t Stack {};
  Stack.ss_sp = AltStack;
  Stack.ss_size = sizeof(AltStack);
  sigaltstack(&Stack, nullptr);

  struct sigaction act {};
  act.sa_sigaction = Handler;
  act.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigaction(SIGSEGV, &act, nullptr);
  act.sa_sigaction = SkipUD2;
  sigaction(SIGILL, &act, nullptr);
}

PAIR(pair_store, "nop", "mov [" SP "], " A, "mov [" SP " + " WORD "], " C, "mov " D ", [" SP "]");
PAIR(pair_load, "nop", "mov " A ", [" SP "]", "mov " C ", [" SP " + " WORD "]", "nop");
PAIR(pair_push, "nop", "push " A, "push " C, "nop");
PAIR(pair_pop, "nop", "pop " A, "pop " C, "nop");
PAIR(pair_pop_same, "nop", "pop " A, "pop " A, "nop");
PAIR(pair_load_vector, "nop", "movsd xmm0, [" SP "]", "movsd xmm1, [" SP " + 8]", "movd eax, xmm0; movd ecx, xmm1");
PAIR(pair_store_carry, "mov edx, -1; add edx, 2", "mov [" SP "], " A, "mov [" SP " + " WORD "], " C, "adc " C ", 0");
PAIR(pair_store_cmc, "mov edx, -1; add edx, 2", "mov [" SP "], " A "; cmc", "mov [" SP " + " WORD "], " C, "adc " C ", 0");
PAIR(pair_push_flags, "cmp eax, eax", PUSHF, PUSHF, "nop");
// Only the setp needs PF, and FEX can keep that in a register of the block.
PAIR(pair_push_pf_clear, "mov eax, 0x0000; sahf", "push " A, "push " C, "setp dl; add " SI ", 1");
PAIR(pair_push_pf_set, "mov eax, 0x0400; sahf", "push " A, "push " C, "setp dl; add " SI ", 1");
PAIR(pair_push_equal, "pxor xmm0, xmm0; ucomisd xmm0, xmm0", "push " A, "push " C, "setp dl; add " SI ", 1");
PAIR(pair_push_unordered, "pcmpeqd xmm0, xmm0; ucomisd xmm0, xmm0", "push " A, "push " C, "setp dl; add " SI ", 1");
// The same for a float compare whose result goes through AH
PAIR(pair_push_equal_lahf, "pxor xmm0, xmm0; ucomisd xmm0, xmm0", "push " A, "push " C,
     "mov esi, eax; lahf; movzx edx, ah; shr edx, 2; and edx, 1; mov eax, esi");
// PF of the compare and of the test are the same here. So the cmp changes it in between, and the first setp keeps FEX from removing that.
PAIR(pair_push_equal_test, "pxor xmm0, xmm0; ucomisd xmm0, xmm0; lahf; cmp ecx, 0; setp dh; test ah, 0x44", "push " A, "push " C,
     "setp dl; add " SI ", 1");
PAIR(pair_push_unordered_test, "pcmpeqd xmm0, xmm0; ucomisd xmm0, xmm0; lahf; cmp ecx, 2; setp dh; test ah, 0x44", "push " A, "push " C,
     "setp dl; add " SI ", 1");
PAIR(pair_store_x87, "fld1", "mov [" SP "], " A, "mov [" SP " + " WORD "], " C, "fistp dword ptr [" SP "]; mov edx, [" SP "]");
PAIR(pair_store_x87_branch, "fld1", "mov [" SP "], " A, "mov [" SP " + " WORD "], " C, "jmp 2f; 2: fistp dword ptr [" SP "]; mov edx, [" SP "]");

static Word Load(const uint8_t* Address) {
  Word Value;
  memcpy(&Value, Address, sizeof(Value));
  return Value;
}

static void Store(uint8_t* Address, Word Value) {
  memcpy(Address, &Value, sizeof(Value));
}

TEST_CASE("Signals: second of two neighbouring stack accesses faults") {
  Setup();
  constexpr size_t W = sizeof(Word);
  auto* const High = Pages + 2 * PageSize;
  auto* const Low = Pages + PageSize;
  const auto Is = [](const uint8_t* Label) {
    return Seen.IP == reinterpret_cast<uintptr_t>(Label);
  };
  const auto At = [](const uint8_t* Address) {
    return Seen.Address == reinterpret_cast<uintptr_t>(Address);
  };
  const auto StackIs = [](const uint8_t* Address) {
    return Seen.Stack == reinterpret_cast<uintptr_t>(Address);
  };

  // The handler sees the first store, which it may overwrite.
  Store(High - W, 0);
  auto R = Run(pair_store, High - W);
  CHECK(Is(pair_store_second));
  CHECK(At(High));
  CHECK(StackIs(High - W));
  CHECK(R.RegD == 0x1111);
  CHECK(Load(High) == 0x2222);
  R = Run(pair_store, High - W, [](greg_t* Regs) {
    Store(reinterpret_cast<uint8_t*>(Regs[IndexSP]), 5);
    Regs[IndexA] = 6;
    Regs[IndexC] = 7;
  });
  CHECK(R.RegD == 5);
  CHECK(R.RegA == 6);
  CHECK(Load(High) == 7);

  // It can also skip the second instruction.
  Store(High, 0);
  Run(pair_store, High - W, [](greg_t* Regs) { Regs[IndexIP] += pair_store_second - pair_store_first + 1; });
  CHECK(Load(High - W) == 0x1111);
  CHECK(Load(High) == 0);

  Store(High - W, 0xAAAA);
  Store(High, 0xBBBB);
  R = Run(pair_load, High - W, nullptr, PF_USER);
  CHECK(Is(pair_load_second));
  CHECK(At(High));
  CHECK(Seen.RegA == 0xAAAA);
  CHECK(Seen.RegC == 0x2222);
  CHECK(R.RegA == 0xAAAA);
  CHECK(R.RegC == 0xBBBB);
  R = Run(pair_load, High - W, [](greg_t* Regs) { Regs[IndexA] = 8; }, PF_USER);
  CHECK(R.RegA == 8);
  CHECK(R.RegC == 0xBBBB);

  R = Run(pair_push, Low + W);
  CHECK(Is(pair_push_second));
  CHECK(At(Low - W));
  CHECK(StackIs(Low));
  CHECK(Load(Low) == 0x1111);
  CHECK(Load(Low - W) == 0x2222);

  R = Run(pair_pop, High - W, nullptr, PF_USER);
  CHECK(Is(pair_pop_second));
  CHECK(At(High));
  CHECK(StackIs(High));
  CHECK(Seen.RegA == 0xAAAA);
  CHECK(R.RegA == 0xAAAA);
  CHECK(R.RegC == 0xBBBB);

  R = Run(pair_pop_same, High - W, nullptr, PF_USER);
  CHECK(Is(pair_pop_same_second));
  CHECK(Seen.RegA == 0xAAAA);
  CHECK(R.RegA == 0xBBBB);

  const uint64_t Values[] = {0xCCCC, 0xDDDD};
  memcpy(High - 8, Values, sizeof(Values));
  R = Run(pair_load_vector, High - 8, nullptr, PF_USER);
  CHECK(Is(pair_load_vector_second));
  CHECK(static_cast<uint32_t>(R.RegA) == 0xCCCC);
  CHECK(static_cast<uint32_t>(R.RegC) == 0xDDDD);

  R = Run(pair_store_carry, High - W);
  CHECK(Is(pair_store_carry_second));
  CHECK(R.RegC == 0x2223);

  // An instruction between the two that only changes the carry
  R = Run(pair_store_cmc, High - W);
  CHECK(Is(pair_store_cmc_second));
  CHECK(R.RegC == 0x2222);

  Run(pair_push_flags, Low + W);
  CHECK(Is(pair_push_flags_second));
  CHECK(StackIs(Low));
  CHECK((Load(Low) & 0x8D5) == 0x44);
  CHECK((Load(Low - W) & 0x8D5) == 0x44);

  // PF may only be in a register of the block at the fault. FEX repeats both pushes then and reports the first one.
  const struct {
    const uint8_t *Function, *Second;
    Word PF;
  } Parity[] = {
    {pair_push_pf_clear, pair_push_pf_clear_second, 0},
    {pair_push_pf_set, pair_push_pf_set_second, 1},
    {pair_push_equal, pair_push_equal_second, 0},
    {pair_push_unordered, pair_push_unordered_second, 1},
    {pair_push_equal_lahf, pair_push_equal_lahf_second, 0},
    {pair_push_equal_test, pair_push_equal_test_second, 0},
    {pair_push_unordered_test, pair_push_unordered_test_second, 1},
  };
  for (const auto& Test : Parity) {
    Store(Low - W, 0);
    R = Run(Test.Function, Low + W);
    CHECK(StackIs(Is(Test.Second) ? Low : Low + W));
    CHECK((R.RegD & 0xFF) == Test.PF);
    CHECK(Load(Low) == R.RegA);
    CHECK(Load(Low - W) == 0x2222);
  }

  // The x87 stack is not in the context at the fault, so FEX repeats both stores here and reports the first one.
  for (const auto* Function : {pair_store_x87, pair_store_x87_branch}) {
    Store(High, 0);
    R = Run(Function, High - W);
    CHECK(static_cast<uint32_t>(R.RegD) == 1);
    CHECK(Load(High) == 0x2222);
  }

  // Both fault, and the first one is reported. The ud2 changes what Linux keeps of the last fault, which the frame must not get here.
  __asm volatile("ud2");
  R = Run(pair_push, Low);
  CHECK(Is(pair_push_first));
  CHECK(At(Low - W));
  CHECK(StackIs(Low));
  CHECK(Load(Low - W) == 0x1111);
  CHECK(Load(Low - 2 * W) == 0x2222);
  __asm volatile("ud2");
  R = Run(pair_store, High);
  CHECK(Is(pair_store_first));
  CHECK(At(High));
  CHECK(R.RegD == 0x1111);
  munmap(Pages, 3 * PageSize);
}
