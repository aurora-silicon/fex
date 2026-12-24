#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

// The rounding mode of conversions to integer after a fault in an x87 instruction. With FEX_X87REDUCEDPRECISION=1, FEX also has to keep the
// mode of the host the same as the one in the control word.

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

struct Output {
  int32_t Value;
  uint16_t Mode;
};

using Function = void (*)(Output*, const Input*, void* Memory);

// A function that loads the value, sets the mode, runs the instructions and sets the mode back to nearest.
// DI is the output, SI the input and DX the memory.
#define CODE(Name, Instructions)                            \
  extern "C" char Name[];                                   \
  __asm(".text; " #Name ": " ARGS "fld qword ptr [" SI "];" \
        "fldcw [" SI " + 8];" Instructions "fldcw [" SI " + 10];" RETURN);

// The handler goes on at the second label if the instruction at the first one faults.
CODE(FaultInFldenv, "FldenvFault: fldenv [" DX "]; AfterFldenvFault: fnstcw [" DI " + 4]; fistp dword ptr [" DI "];")

extern "C" {
extern const char FldenvFault[], AfterFldenvFault[];
}

static void SkipInstruction(int Signal, siginfo_t*, void* Context) {
  auto& IP = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_IP];
  const auto Address = [](const char* Label) {
    return static_cast<greg_t>(reinterpret_cast<uintptr_t>(Label));
  };
  if (IP == Address(FldenvFault)) {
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

// If the environment is only partly readable, FLDENV must not change the control word or the rounding mode.
TEST_CASE("x87 rounding: fault in FLDENV") {
  FaultingPage Page;
  uint8_t* Environment = Page.Address - 4;
  const uint16_t Truncate = 0xf7f;
  memcpy(Environment, &Truncate, sizeof(Truncate));

  const Input Nearest {2.75, 0x37f, 0x37f};
  Output Out {};
  reinterpret_cast<Function>(FaultInFldenv)(&Out, &Nearest, Environment);
  CHECK(Out.Mode == Nearest.Mode);
  CHECK(Out.Value == 3);
}
