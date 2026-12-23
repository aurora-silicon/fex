// REPNE SCAS and REPE CMPS run into a page that can't be read. The handler of the fault can make it readable, or change registers in its
// frame and send the instruction to other memory. The instruction then goes on with exactly the registers in the frame.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <ucontext.h>

namespace {
#ifdef __x86_64__
constexpr int AX = REG_RAX, CX = REG_RCX, SI = REG_RSI, DI = REG_RDI;
#else
constexpr int AX = REG_EAX, CX = REG_ECX, SI = REG_ESI, DI = REG_EDI;
#endif

constexpr size_t PageSize = 4096;
constexpr uintptr_t Count = 1000;

struct Registers {
  uintptr_t SI, DI, CX;
  bool Equal;
};

sigjmp_buf JumpBuffer;
volatile int Faults;
volatile uintptr_t FaultAddress;
volatile uintptr_t FaultSI, FaultDI, FaultCX;
void (*Repair)(greg_t* Regs);

void Handler(int, siginfo_t* Info, void* Context) {
  Faults = Faults + 1;
  if (Faults > 1) {
    // Each search has one page that faults. If it comes back here, it doesn't use what the handler changed.
    siglongjmp(JumpBuffer, 1);
  }
  auto* Regs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  FaultAddress = reinterpret_cast<uintptr_t>(Info->si_addr);
  FaultSI = Regs[SI];
  FaultDI = Regs[DI];
  FaultCX = Regs[CX];
  Repair(Regs);
}

void InstallHandler() {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &Action, nullptr) == 0);
}

__attribute__((noinline)) Registers Scas(const uint8_t* To, uintptr_t Length, uint8_t Value) {
  uintptr_t A = Value;
  Registers Result {0, reinterpret_cast<uintptr_t>(To), Length, false};
  __asm volatile(".byte 0xf2, 0xae" // repne scasb
                 : "+D"(Result.DI), "+c"(Result.CX), "+a"(A), "=@ccz"(Result.Equal)::"memory");
  return Result;
}

__attribute__((noinline)) Registers Cmps(const uint8_t* From, const uint8_t* To, uintptr_t Length) {
  Registers Result {reinterpret_cast<uintptr_t>(From), reinterpret_cast<uintptr_t>(To), Length, false};
  __asm volatile(".byte 0xf3, 0xa6" // repe cmpsb
                 : "+S"(Result.SI), "+D"(Result.DI), "+c"(Result.CX), "=@ccz"(Result.Equal)::"memory");
  return Result;
}

// Runs Search once. Returns false if it came back to the same fault.
template<typename T>
bool Run(void (*NewRepair)(greg_t*), T&& Search) {
  Repair = NewRepair;
  Faults = 0;
  if (sigsetjmp(JumpBuffer, 1)) {
    return false;
  }
  Search();
  return true;
}

uint8_t* Map(size_t Pages) {
  auto Ptr = static_cast<uint8_t*>(mmap(nullptr, Pages * PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Ptr != MAP_FAILED);
  memset(Ptr, 'a', Pages * PageSize);
  return Ptr;
}

uint8_t* Second; // This page faults. The one in front of it doesn't.
uint8_t* Other;
uint8_t* Other2;

uintptr_t Address(const uint8_t* Ptr) {
  return reinterpret_cast<uintptr_t>(Ptr);
}

void Unprotect() {
  mprotect(Second, PageSize, PROT_READ | PROT_WRITE);
}
} // namespace

TEST_CASE("string search: the fault handler changes registers") {
  InstallHandler();
  Second = Map(2) + PageSize;
  Other = Map(1);
  Other2 = Map(1);
  uint8_t* const Same = Map(2);
  Second[5] = 'b';
  Second[30] = 'x';

  // With this many elements in front of the page, so that the first load from it is one of a single element or a larger one.
  for (uintptr_t Before = 0; Before <= 40; ++Before) {
    CAPTURE(Before);
    const uint8_t* const Start = Second - Before;
    const uint8_t* const SameStart = Same + 7;
    Registers Result {};
    memset(Other, 'a', PageSize);
    memset(Other2, 'a', PageSize);
    Other[20] = 'x';
    REQUIRE(mprotect(Second, PageSize, PROT_NONE) == 0);

    const auto CheckFrame = [&](uintptr_t Pointer) {
      CHECK(Faults == 1);
      CHECK(FaultAddress == Address(Second));
      CHECK(Pointer == Address(Second));
      CHECK(FaultCX == Count - Before);
    };

    // SCAS goes on in other memory.
    CHECK(Run([](greg_t* Regs) { Regs[DI] = Address(Other); }, [&] { Result = Scas(Start, Count, 'x'); }));
    CheckFrame(FaultDI);
    CHECK(Result.DI == Address(Other) + 21);
    CHECK(Result.CX == Count - Before - 21);
    CHECK(Result.Equal);

    // CMPS goes on in other memory, with the first pointer, the second one and both.
    CHECK(Run([](greg_t* Regs) { Regs[SI] = Address(Other); }, [&] { Result = Cmps(Start, SameStart, Count); }));
    CheckFrame(FaultSI);
    CHECK(Result.SI == Address(Other) + 21);
    CHECK(Result.DI == Address(SameStart) + Before + 21);
    CHECK(Result.CX == Count - Before - 21);
    CHECK(!Result.Equal);

    CHECK(Run([](greg_t* Regs) { Regs[DI] = Address(Other); }, [&] { Result = Cmps(SameStart, Start, Count); }));
    CheckFrame(FaultDI);
    CHECK(Result.SI == Address(SameStart) + Before + 21);
    CHECK(Result.DI == Address(Other) + 21);
    CHECK(Result.CX == Count - Before - 21);
    CHECK(!Result.Equal);

    // The first element differs from the one that the pointer that didn't fault had before.
    Other[0] = Other2[0] = 'q';
    const auto BothPointers = [](greg_t* Regs) {
      Regs[SI] = Address(Other);
      Regs[DI] = Address(Other2);
    };
    CHECK(Run(BothPointers, [&] { Result = Cmps(Start, SameStart, Count); }));
    CheckFrame(FaultSI);
    CHECK(Result.SI == Address(Other) + 21);
    CHECK(Result.DI == Address(Other2) + 21);
    CHECK(Result.CX == Count - Before - 21);
    CHECK(Run(BothPointers, [&] { Result = Cmps(SameStart, Start, Count); }));
    CheckFrame(FaultDI);
    CHECK(Result.SI == Address(Other) + 21);
    CHECK(Result.DI == Address(Other2) + 21);
    CHECK(Result.CX == Count - Before - 21);

    // The handler makes the page readable, and nothing else.
    CHECK(Run([](greg_t*) { Unprotect(); }, [&] { Result = Scas(Start, Count, 'x'); }));
    CheckFrame(FaultDI);
    CHECK(Result.DI == Address(Second) + 31);
    CHECK(Result.CX == Count - Before - 31);
    CHECK(Result.Equal);

    // It also changes the value to search for.
    REQUIRE(mprotect(Second, PageSize, PROT_NONE) == 0);
    const auto NewValue = [](greg_t* Regs) {
      Unprotect();
      Regs[AX] = 'b';
    };
    CHECK(Run(NewValue, [&] { Result = Scas(Start, Count, 'x'); }));
    CheckFrame(FaultDI);
    CHECK(Result.DI == Address(Second) + 6);
    CHECK(Result.CX == Count - Before - 6);
    CHECK(Result.Equal);

    // Or how many elements are left.
    REQUIRE(mprotect(Second, PageSize, PROT_NONE) == 0);
    const auto NewCount = [](greg_t* Regs) {
      Unprotect();
      Regs[CX] = 3;
    };
    CHECK(Run(NewCount, [&] { Result = Scas(Start, Count, 'x'); }));
    CheckFrame(FaultDI);
    CHECK(Result.DI == Address(Second) + 3);
    CHECK(Result.CX == 0);
    CHECK(!Result.Equal);
  }

  munmap(Second - PageSize, 2 * PageSize);
  munmap(Other, PageSize);
  munmap(Other2, PageSize);
  munmap(Same, 2 * PageSize);
}

TEST_CASE("string search: another thread protects the page meanwhile") {
  InstallHandler();
  Second = Map(1);
  Other = Map(1);
  Second[PageSize - 1] = Other[PageSize - 1] = 'x';

  std::atomic<bool> Stop {false};
  std::thread Protector([&] {
    while (!Stop.load(std::memory_order_relaxed)) {
      mprotect(Second, PageSize, PROT_NONE);
      std::this_thread::yield();
      Unprotect();
      std::this_thread::yield();
    }
  });

  // The page can fault anywhere. The search goes on at the same place in the copy, which never faults.
  bool AllReturned = true, AllRight = true, FramesRight = true;
  const auto End = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (AllReturned && std::chrono::steady_clock::now() < End) {
    Registers Result {};
    AllReturned &= Run([](greg_t* Regs) { Regs[DI] = Address(Other) + (Regs[DI] - Address(Second)); }, [&] { Result = Scas(Second, PageSize, 'x'); });
    AllRight &= Result.DI == Address(Faults ? Other : Second) + PageSize && Result.CX == 0 && Result.Equal;
    if (Faults) {
      FramesRight &= FaultDI - Address(Second) < PageSize && FaultCX == PageSize - (FaultDI - Address(Second));
    }
  }
  Stop = true;
  Protector.join();
  CHECK(AllReturned);
  CHECK(AllRight);
  CHECK(FramesRight);

  munmap(Second, PageSize);
  munmap(Other, PageSize);
}
