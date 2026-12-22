#include <catch2/catch_test_macros.hpp>

#include <csetjmp>
#include <signal.h>
#include <stdint.h>
#include <ucontext.h>

// A compare against memory whose flags are never read still has to perform
// the load, because the load can fault. HotSpot's C1 relies on this for its
// explicit null checks: `cmp rax, [reg]` with the flags dead, and the SIGSEGV
// at that address becomes the NullPointerException. FEX used to remove the
// load together with the dead flag calculation, so the null receiver went on
// to fault at a later instruction instead.

static sigjmp_buf JumpBuffer;
static volatile int Faulted;

static void SIGSEGVHandler(int, siginfo_t*, void*) {
  Faulted = 1;
  siglongjmp(JumpBuffer, 1);
}

TEST_CASE("Signals: load with dead flags still faults") {
  struct sigaction act {};
  act.sa_sigaction = SIGSEGVHandler;
  act.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &act, nullptr);

  uint32_t Counter = 0;
  uintptr_t Null = 0;
  Faulted = 0;

  if (sigsetjmp(JumpBuffer, 1) == 0) {
    // The add overwrites every flag the compare produced, so only the
    // fault from the load is observable.
    __asm volatile("cmp %[Null], [%[Null]];"
                   "add dword ptr [%[Counter]], 1;"
                   :
                   : [Null] "r"(Null), [Counter] "r"(&Counter)
                   : "cc", "memory");
  }

  CHECK(Faulted == 1);
  CHECK(Counter == 0);
}

// N and V of a byte compare take extra work, and only the path that is not taken
// reads them. The handler of the load in between has to find them too.
#ifdef __x86_64__
#define PUSH_FLAGS "pushfq; pop rax;"
#else
#define PUSH_FLAGS "pushfd; pop eax;"
#endif

static volatile greg_t FlagsInHandler;

static void SIGSEGVFlagsHandler(int, siginfo_t*, void* Context) {
  FlagsInHandler = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_EFL];
  Faulted = 1;
  siglongjmp(JumpBuffer, 1);
}

TEST_CASE("Signals: flags of a byte compare in front of a load that faults") {
  struct sigaction act {};
  act.sa_sigaction = SIGSEGVFlagsHandler;
  act.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &act, nullptr);

  uint32_t Readable = 0;
  for (const bool Fault : {false, true}) {
    volatile uintptr_t Address = Fault ? 0 : reinterpret_cast<uintptr_t>(&Readable);
    uint32_t Value = 200;
    Faulted = 0;
    FlagsInHandler = 0;

    if (sigsetjmp(JumpBuffer, 1) == 0) {
      uintptr_t Flags = 0;
      __asm volatile("movzx ecx, cl;"
                     "cmp cl, 5;"
                     "mov edx, [%[Address]];"
                     "je 1f;" PUSH_FLAGS "1:;"
                     "xor ecx, ecx;"
                     : "=a"(Flags), "+c"(Value)
                     : [Address] "S"(Address)
                     : "cc", "edx", "memory");
      FlagsInHandler = Flags;
    }

    CHECK(Faulted == Fault);
    // 200 - 5 = 195 sets SF, and leaves CF, ZF and OF clear.
    CHECK((FlagsInHandler & 0x8c1) == 0x80);
  }
}

// Here the flags are read if the operands are equal, where they would be known without the compare.
TEST_CASE("Signals: flags of a byte compare in front of a load that faults, read if equal") {
  struct sigaction act {};
  act.sa_sigaction = SIGSEGVFlagsHandler;
  act.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &act, nullptr);

#define COMPARE_AND_FAULT(Value, Compare, ExpectedFlags)                                                 \
  do {                                                                                                   \
    uint32_t Operand = Value;                                                                            \
    uintptr_t Flags = 0;                                                                                 \
    Faulted = 0;                                                                                         \
    if (sigsetjmp(JumpBuffer, 1) == 0) {                                                                 \
      __asm volatile("movzx ecx, cx;" Compare "mov edx, [esi]; jne 1f;" PUSH_FLAGS "1:; xor ecx, ecx;"   \
                     : "+a"(Flags), "+c"(Operand)                                                        \
                     : "S"(0)                                                                            \
                     : "cc", "edx", "memory");                                                           \
    }                                                                                                    \
    CHECK(Faulted == 1);                                                                                 \
    CHECK((FlagsInHandler & 0x8c1) == ExpectedFlags);                                                    \
  } while (0)

  COMPARE_AND_FAULT(200, "cmp cl, 5;", 0x80);          // SF
  COMPARE_AND_FAULT(200, "cmp cl, 0;", 0x80);          // SF
  COMPARE_AND_FAULT(100, "cmp cl, 200;", 0x881);       // OF, SF and CF
  COMPARE_AND_FAULT(0x8005, "cmp cx, 5;", 0x80);       // SF
  COMPARE_AND_FAULT(200, "cmp cl, 200;", 0x40);        // ZF
}
