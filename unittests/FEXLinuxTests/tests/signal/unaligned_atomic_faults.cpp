// SPDX-License-Identifier: MIT
// FEX emulates atomics at unaligned addresses in its SIGBUS handler, so faults of the guest's memory come from there.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>

namespace {
constexpr size_t PageSize = 4096;

volatile sig_atomic_t Hits;

void CountHit(int) {
  Hits = Hits + 1;
}

void SetHandler(int Signal, void (*Handler)(int), int Flags = 0) {
  struct sigaction Action {};
  Action.sa_handler = Handler;
  Action.sa_flags = Flags;
  REQUIRE(::sigaction(Signal, &Action, nullptr) == 0);
}

void SetHandler(int Signal, void (*Handler)(int, siginfo_t*, void*), int Flags = 0) {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = Flags | SA_SIGINFO;
  REQUIRE(::sigaction(Signal, &Action, nullptr) == 0);
}

// Sets a handler, and goes back to the default one in the end.
class ScopedHandler final {
public:
  template<typename F>
  ScopedHandler(int Signal, F Handler, int Flags = 0)
    : Signal {Signal} {
    SetHandler(Signal, Handler, Flags);
  }
  ~ScopedHandler() {
    // Without REQUIRE, as that would throw
    ::signal(Signal, SIG_DFL);
  }
  ScopedHandler(const ScopedHandler&) = delete;
  ScopedHandler& operator=(const ScopedHandler&) = delete;

private:
  int Signal;
};

char* Map(size_t Size, int Prot, int Flags = MAP_PRIVATE) {
  void* Memory = ::mmap(nullptr, Size, Prot, Flags | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Memory != MAP_FAILED);
  return static_cast<char*>(Memory);
}
} // namespace

TEST_CASE("Faults at unaligned atomics") {
  static char* Memory;
  static bool Jump;
  static sigjmp_buf JumpBuffer;
  static uintptr_t FaultAddress;
  static uint64_t ErrorCode;
  Memory = Map(PageSize, PROT_READ | PROT_WRITE);
  auto Value = reinterpret_cast<uint32_t*>(Memory + 61);

  const ScopedHandler UserHandler(SIGUSR1, CountHit);
  const ScopedHandler SegfaultHandler(SIGSEGV, [](int, siginfo_t* Info, void* Context) {
    FaultAddress = reinterpret_cast<uintptr_t>(Info->si_addr);
    ErrorCode = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_ERR];
    ::mprotect(Memory, PageSize, PROT_READ | PROT_WRITE);
    // Signals still arrive in this handler.
    ::raise(SIGUSR1);
    if (Jump) {
      ::siglongjmp(JumpBuffer, 1);
    }
  });

  Hits = 0;
  int WrongValues {};
  int WrongAddresses {};
  int WrongErrorCodes {};
  constexpr int Rounds = 200;
  for (int i = 0; i < Rounds; ++i) {
    Jump = i % 2;
    *Value = 5;
    ::mprotect(Memory, PageSize, PROT_READ);
    if (sigsetjmp(JumpBuffer, 1) == 0) {
      __asm__ volatile("lock add dword ptr [%0], 3;" : : "r"(Value) : "memory", "cc");
    }
    WrongValues += *Value != (Jump ? 5 : 8);
    WrongAddresses += FaultAddress != reinterpret_cast<uintptr_t>(Value);
    // The bits for a page that is there, a write and user mode
    WrongErrorCodes += ErrorCode != 7;
    ::raise(SIGUSR1);
  }
  CHECK(WrongValues == 0);
  CHECK(WrongAddresses == 0);
  CHECK(WrongErrorCodes == 0);
  CHECK(Hits == 2 * Rounds);

  ::munmap(Memory, PageSize);
}

// A SIGSEGV that another process sends during the emulation must not end it, but one that the emulation causes must.
TEST_CASE("Faults at unaligned atomics while another process sends SIGSEGV") {
  static char* Memory;
  Memory = Map(PageSize, PROT_READ | PROT_WRITE);
  auto Value = reinterpret_cast<uint32_t*>(Memory + 61);

  const auto Handler = [](int, siginfo_t* Info, void*) {
    if (Info->si_code <= 0) {
      Hits = Hits + 1;
    } else {
      ::mprotect(Memory, PageSize, PROT_READ | PROT_WRITE);
    }
  };
  const ScopedHandler SegfaultHandler(SIGSEGV, Handler, SA_RESTART);

  const auto Work = [&] {
    *Value = 5;
    ::mprotect(Memory, PageSize, PROT_READ);
    __asm__ volatile("lock add dword ptr [%0], 3;" : : "r"(Value) : "memory", "cc");
    return *Value == 8;
  };
  REQUIRE(Work());

  // The other process sends many thousand signals per second.
  Hits = 0;
  auto Start = reinterpret_cast<std::atomic<bool>*>(Map(PageSize, PROT_READ | PROT_WRITE, MAP_SHARED));
  // If this process dies, the parent of the sender is one that must not get signals.
  const pid_t Receiver = ::getpid();
  const pid_t Sender = ::fork();
  REQUIRE(Sender >= 0);
  if (Sender == 0) {
    ::prctl(PR_SET_PDEATHSIG, SIGKILL);
    while (!*Start && ::getppid() == Receiver) {
      ::usleep(100);
    }
    for (int i = 0; i < 30'000 && ::getppid() == Receiver; ++i) {
      ::kill(Receiver, SIGSEGV);
      for (volatile int Delay = 0; Delay < 3000; Delay = Delay + 1) {}
    }
    ::_exit(0);
  }

  *Start = true;
  size_t Failures {};
  size_t WrongMasks {};
  while (::waitpid(Sender, nullptr, WNOHANG) != Sender) {
    Failures += !Work();
    sigset_t Mask;
    ::sigprocmask(SIG_SETMASK, nullptr, &Mask);
    WrongMasks += ::sigismember(&Mask, SIGSEGV) != 0;
  }
  CHECK(Failures == 0);
  CHECK(WrongMasks == 0);
  CHECK(Hits > 0);

  ::munmap(Start, PageSize);
  ::munmap(Memory, PageSize);
}

// The program must not see half of the result, or get the addition twice.
TEST_CASE("Faults at an atomic across two pages") {
  static char* Memory;
  static char* Address;
  static uint64_t ValueAtFault;
  static void* FaultAddress;
  Memory = Map(2 * PageSize, PROT_READ | PROT_WRITE);

  const ScopedHandler SegfaultHandler(SIGSEGV, [](int, siginfo_t* Info, void*) {
    ::mprotect(Memory, 2 * PageSize, PROT_READ | PROT_WRITE);
    ::memcpy(&ValueAtFault, Address, sizeof(ValueAtFault));
    FaultAddress = Info->si_addr;
  });

  struct {
    const char* Name;
    size_t Size;
    // The value in memory is Old.
    void (*Add)(void* Value, uint64_t Old);
  } static constexpr Atomics[] {
    {"lock add word", 2,
     [](void* Value, uint64_t) {
       __asm__ volatile("lock add word ptr [%0], 1;" : : "r"(Value) : "memory", "cc");
     }},
    {"lock add dword", 4,
     [](void* Value, uint64_t) {
       __asm__ volatile("lock add dword ptr [%0], 1;" : : "r"(Value) : "memory", "cc");
     }},
#ifdef __x86_64__
    {"lock add qword", 8,
     [](void* Value, uint64_t) {
       __asm__ volatile("lock add qword ptr [%0], 1;" : : "r"(Value) : "memory", "cc");
     }},
#endif
    {"lock cmpxchg8b", 8,
     [](void* Value, uint64_t Old) {
       const uint64_t New = Old + 1;
       auto OldLower = static_cast<uint32_t>(Old);
       auto OldUpper = static_cast<uint32_t>(Old >> 32);
       __asm__ volatile("lock cmpxchg8b qword ptr [%[Value]];"
                        : "+a"(OldLower), "+d"(OldUpper)
                        : [Value] "S"(Value), "b"(static_cast<uint32_t>(New)), "c"(static_cast<uint32_t>(New >> 32))
                        : "memory", "cc");
     }},
  };

  for (const auto& Atomic : Atomics) {
    // The carry goes from the first byte to the last one, so from the lower page to the upper one.
    const uint64_t After = 1ULL << (8 * Atomic.Size - 8);
    const uint64_t Before = After - 1;
    for (size_t Offset = 1; Offset < Atomic.Size; ++Offset) {
      Address = Memory + PageSize - Offset;
      for (char* ReadOnlyPage : {Memory, Memory + PageSize}) {
        INFO(Atomic.Name << " " << Offset << " bytes before the page end");
        ::memcpy(Address, &Before, sizeof(Before));
        ValueAtFault = 0;
        ::mprotect(ReadOnlyPage, PageSize, PROT_READ);
        Atomic.Add(Address, Before);
        CHECK(ValueAtFault == Before);
        CHECK(::memcmp(Address, &After, sizeof(After)) == 0);
        CHECK(FaultAddress == std::max(Address, ReadOnlyPage));
      }

      INFO(Atomic.Name << " " << Offset << " bytes before the page end, without access to both pages");
      ::memcpy(Address, &Before, sizeof(Before));
      ::mprotect(Memory, 2 * PageSize, PROT_NONE);
      Atomic.Add(Address, Before);
      CHECK(ValueAtFault == Before);
      CHECK(FaultAddress == Address);
    }
  }

  ::munmap(Memory, 2 * PageSize);
}

TEST_CASE("Faults at an atomic whose compare fails") {
  static char* Memory;
  Memory = Map(2 * PageSize, PROT_READ | PROT_WRITE);
  const ScopedHandler SegfaultHandler(SIGSEGV, [](int) {
    Hits = Hits + 1;
    ::mprotect(Memory, 2 * PageSize, PROT_READ | PROT_WRITE);
  });

  // It needs write access all the same.
  struct {
    size_t Offset;
    size_t ReadOnlyPage;
  } static constexpr Cases[] {{14, 0}, {PageSize - 2, 0}, {PageSize - 2, 1}};
  for (const auto& Case : Cases) {
    auto Value = reinterpret_cast<uint32_t*>(Memory + Case.Offset);
    INFO("Offset " << Case.Offset << ", read-only page " << Case.ReadOnlyPage);
    *Value = 5;
    Hits = 0;
    ::mprotect(Memory + Case.ReadOnlyPage * PageSize, PageSize, PROT_READ);
    uint32_t Expected = 6;
    __asm__ volatile("lock cmpxchg dword ptr [%[Value]], %[Desired];"
                     : "+a"(Expected)
                     : [Value] "r"(Value), [Desired] "r"(7)
                     : "memory", "cc");
    CHECK(Expected == 5);
    CHECK(*Value == 5);
    CHECK(Hits == 1);
  }

  ::munmap(Memory, 2 * PageSize);
}

// A garbage collector does this. The access can also go away between the two stores of an atomic across 16 bytes.
static void AddWhileWriteProtected(size_t Offset) {
  static char* Memory;
  static const volatile uint32_t* Value;
  static volatile uint32_t Expected;
  static volatile sig_atomic_t WrongAtFault;
  Memory = Map(2 * PageSize, PROT_READ | PROT_WRITE);
  Value = reinterpret_cast<uint32_t*>(Memory + Offset);
  Expected = 0;
  WrongAtFault = 0;
  Hits = 0;
  const ScopedHandler SegfaultHandler(SIGSEGV, [](int) {
    Hits = Hits + 1;
    WrongAtFault = WrongAtFault + (*Value != Expected);
    ::mprotect(Memory, 2 * PageSize, PROT_READ | PROT_WRITE);
  });

  std::atomic<bool> Stop {};
  std::thread Protector {[&] {
    while (!Stop) {
      ::mprotect(Memory, PageSize, PROT_READ);
      for (volatile int Delay = 0; Delay < 300; Delay = Delay + 1) {}
    }
  }};
  // Changes the byte right behind an atomic across the two pages
  std::thread Neighbour {[&] {
    while (!Stop) {
      __asm__ volatile("inc byte ptr [%0];" : : "r"(Memory + PageSize + 2) : "memory", "cc");
    }
  }};
  // Changes both halves
  constexpr uint32_t Step = 0x0101'0101;
  while (Hits < 5'000) {
    __asm__ volatile("lock add dword ptr [%0], %1;" : : "r"(Value), "r"(Step) : "memory", "cc");
    Expected = Expected + Step;
  }
  Stop = true;
  Protector.join();
  Neighbour.join();
  CAPTURE(Offset);
  CHECK(*Value == Expected);
  CHECK(WrongAtFault == 0);
  ::munmap(Memory, 2 * PageSize);
}

TEST_CASE("Another thread write-protects the memory of an atomic") {
  // Across two pages, and in one page
  AddWhileWriteProtected(PageSize - 2);
  AddWhileWriteProtected(14);
}
