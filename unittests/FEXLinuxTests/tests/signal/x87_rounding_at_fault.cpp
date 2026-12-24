#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

// Conversions to integer between two FLDCW have to use the mode of the first one, also if a fault between the two makes the thread go on
// elsewhere. With FEX_X87REDUCEDPRECISION=1, the JIT leaves out what that FLDCW does to the host.

#ifdef __x86_64__
#define REG_IP REG_RIP
#define DI "rdi"
#define SI "rsi"
#define DX "rdx"
#define ARGS ""
#define RETURN "ret;"
#else
#define REG_IP REG_EIP
#define DI "edi"
#define SI "esi"
#define DX "edx"
#define ARGS "push esi; push edi; mov edi, [esp + 12]; mov esi, [esp + 16]; mov edx, [esp + 20];"
#define RETURN "pop edi; pop esi; ret;"
#endif

struct Input {
  double Value;
  uint16_t Mode;
  uint16_t Nearest;
};
static const Input Truncate {2.75, 0xf7f, 0x37f};

struct Output {
  int32_t Value;
  uint16_t Mode;
};

using Function = void (*)(Output*, const Input*, void* Memory);

// A function that loads the value, sets the mode, runs the instructions and sets the mode back to nearest.
// DI is the output, SI the input and DX the memory. The jump puts FLD into a block of its own, so that no x87 register is waiting to be
// stored when the instructions store to the page of the code.
#define CODE(Name, Instructions)                                       \
  extern "C" char Name[], Name##End[];                                 \
  __asm(".text; " #Name ": " ARGS "fld qword ptr [" SI "]; jmp 1f; 1:" \
        "fldcw [" SI " + 8];" Instructions "fldcw [" SI " + 10];" RETURN #Name "End:");

// The handler goes on at the second label if the instruction at the first one faults.
CODE(FaultInStore, "StoreFault: mov dword ptr [" DX "], 1; AfterStoreFault: fistp dword ptr [" DI "];")
CODE(FaultInFldenv, "FldenvFault: fldenv [" DX "]; AfterFldenvFault: fnstcw [" DI " + 4]; fistp dword ptr [" DI "];")

// These run on the page that they store to, so that FEX has to leave the block at the store.
CODE(StoreResult, "fistp dword ptr [" DI "];")
CODE(StoreBeforeRound, "mov dword ptr [" DI "], 7; frndint; fistp dword ptr [" DI "];")

extern "C" {
extern const char StoreFault[], AfterStoreFault[], FldenvFault[], AfterFldenvFault[];
}

static void SkipInstruction(int Signal, siginfo_t*, void* Context) {
  auto& IP = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_IP];
  const auto Address = [](const char* Label) {
    return static_cast<greg_t>(reinterpret_cast<uintptr_t>(Label));
  };
  if (IP == Address(StoreFault)) {
    IP = Address(AfterStoreFault);
  } else if (IP == Address(FldenvFault)) {
    IP = Address(AfterFldenvFault);
  } else {
    signal(Signal, SIG_DFL);
  }
}

// Two pages, of which only the first is accessible, and a handler that skips the instructions that fault on the second
class FaultingPage {
public:
  FaultingPage() {
    void* Pages = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Pages != MAP_FAILED);
    Address = static_cast<uint8_t*>(Pages) + 4096;
    REQUIRE(mprotect(Address, 4096, PROT_NONE) == 0);

    struct sigaction act {};
    act.sa_sigaction = SkipInstruction;
    act.sa_flags = SA_SIGINFO;
    REQUIRE(sigaction(SIGSEGV, &act, &OldAction) == 0);
  }
  ~FaultingPage() {
    sigaction(SIGSEGV, &OldAction, nullptr);
    munmap(Address - 4096, 8192);
  }

  uint8_t* Address;

private:
  struct sigaction OldAction {};
};

TEST_CASE("x87 rounding: handler goes on after the instruction") {
  FaultingPage Page;

  struct {
    Input In;
    int32_t Expected;
  } const Cases[] = {
    {Truncate, 2},
    {{2.75, 0x77f, 0x37f}, 2}, // Down
    {{2.25, 0xb7f, 0x37f}, 3}, // Up
  };
  for (const auto& Case : Cases) {
    CAPTURE(Case.In.Mode);
    Output Out {};
    reinterpret_cast<Function>(FaultInStore)(&Out, &Case.In, Page.Address);
    CHECK(Out.Value == Case.Expected);
  }
}

// If the environment is only partly readable, FLDENV must not change the control word or the rounding mode.
TEST_CASE("x87 rounding: fault in FLDENV") {
  FaultingPage Page;
  uint8_t* Environment = Page.Address - 4;
  memcpy(Environment, &Truncate.Mode, sizeof(Truncate.Mode));

  const Input Nearest {2.75, 0x37f, 0x37f};
  Output Out {};
  reinterpret_cast<Function>(FaultInFldenv)(&Out, &Nearest, Environment);
  CHECK(Out.Mode == Nearest.Mode);
  CHECK(Out.Value == 3);
}

static int32_t RunOnOwnPage(const char* Begin, const char* End) {
  auto Page = static_cast<uint8_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);
  memcpy(Page, Begin, End - Begin);

  auto Out = reinterpret_cast<Output*>(Page + 2048);
  reinterpret_cast<Function>(Page)(Out, &Truncate, nullptr);
  const int32_t Value = Out->Value;
  munmap(Page, 4096);
  return Value;
}

TEST_CASE("x87 rounding: store to the page of the code") {
  CHECK(RunOnOwnPage(StoreResult, StoreResultEnd) == 2);
  CHECK(RunOnOwnPage(StoreBeforeRound, StoreBeforeRoundEnd) == 2);
}
