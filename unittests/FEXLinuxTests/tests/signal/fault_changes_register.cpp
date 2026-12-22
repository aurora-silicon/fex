#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <stdint.h>
#include <sys/mman.h>
#include <ucontext.h>

// A handler can change a register and return to the instruction that faulted. Code after it must not rely on what was known about the
// register before, such as that MOVZX cleared everything above its low byte.

#ifdef __x86_64__
#define REG_INDEX REG_RAX
#define SI "rsi"
#else
#define REG_INDEX REG_EAX
#define SI "esi"
#endif

static constexpr size_t PageSize = 4096;
static uint8_t* Page;
static volatile greg_t NewValue;
static volatile int Faults;

static void Handler(int, siginfo_t*, void* Context) {
  ++Faults;
  mprotect(Page, PageSize, PROT_READ | PROT_WRITE);
  static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_INDEX] = NewValue;
}

// Runs the code with EAX = 0 and Page, which faults once, in ESI. Returns EDX.
// Every case is a function of its own. In a common one, the x87 and MMX state of one case would change how the others are compiled.
#define RUN(Code)                                                                                                \
  []() __attribute__((noinline)) {                                                                               \
    uint32_t Result = 0;                                                                                         \
    uintptr_t Value = 0;                                                                                         \
    Faults = 0;                                                                                                  \
    REQUIRE(mprotect(Page, PageSize, PROT_NONE) == 0);                                                           \
    __asm volatile("xor eax, eax;" Code : "+a"(Value), "+d"(Result) : "S"(Page) : "ecx", "edi", "cc", "memory"); \
    CHECK(Faults == 1);                                                                                          \
    return Result;                                                                                               \
  }()

TEST_CASE("Signals: register changed by the handler of a load that faults") {
  Page = static_cast<uint8_t*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);
  Page[0] = 5;

  struct sigaction act {};
  act.sa_sigaction = Handler;
  act.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &act, nullptr);

  // AL is 0 or 5, and AH isn't zero anymore.
  for (const greg_t Value : {0x1200, 0x1205}) {
    const bool IsFive = Value == 0x1205;
    NewValue = Value;

    // In the same block
    CHECK(RUN("movzx eax, al; mov ecx, [" SI "]; cmp al, 5; jne 1f; or edx, 1; 1:") == IsFive);
    CHECK(RUN("movzx eax, al; mov ecx, [" SI "]; test al, al; je 1f; or edx, 1; 1:") == IsFive);
    CHECK(RUN("movzx eax, al; mov ecx, [" SI "]; cmp al, 4; jle 1f; or edx, 1; 1:") == IsFive);
    // The instruction that faults compares the register itself.
    CHECK(RUN("movzx eax, al; cmp al, [" SI "]; jne 1f; or edx, 1; 1:") == IsFive);
    CHECK(RUN("movzx eax, al; cmp [" SI "], al; jne 1f; or edx, 1; 1:") == IsFive);
    // Copied to another register after the fault, which has the changed value then
    CHECK(RUN("movzx eax, al; mov ecx, [" SI "]; mov ecx, eax; cmp cl, 5; jne 1f; or edx, 1; 1:") == IsFive);
    // With a carry that is still needed
    CHECK(RUN("movzx eax, al; mov edi, -1; add edi, 1; mov ecx, [" SI "]; adc edx, 0; cmp al, 5; jne 1f; or edx, 2; 1:") == 1 + IsFive * 2);
    CHECK(RUN("movzx eax, al; mov edi, 1; sub edi, 2; mov ecx, [" SI "]; adc edx, 0; cmp al, 5; jne 1f; or edx, 2; 1:") == 1 + IsFive * 2);
    // With an MMX register that was changed before
    CHECK(RUN("movzx eax, al; mov edi, 8; movd mm0, edi; mov ecx, [" SI "]; cmp al, 5; jne 1f; or edx, 1;"
              "1: movd edi, mm0; add edx, edi; emms;") == 8 + IsFive);
    // With x87 values from before and a compare behind the fault
    CHECK(RUN("movzx eax, al; fld1; fldpi; mov ecx, [" SI "]; faddp; fistp dword ptr [" SI " + 64];"
              "movzx eax, al; cmp al, 5; jne 1f; or edx, 1; 1: add edx, [" SI " + 64];") == 4 + IsFive);
    // In a later block, and in a loop
    CHECK(RUN("movzx eax, al; mov ecx, [" SI "]; test esi, esi; je 1f; cmp al, 5; jne 1f; or edx, 1; 1:") == IsFive);
    CHECK(RUN("mov edi, 3; 2: cmp al, 5; jne 1f; inc edx; 1: mov ecx, [" SI "]; dec edi; jnz 2b;") == (IsFive ? 2 : 0));
  }

  munmap(Page, PageSize);
}
