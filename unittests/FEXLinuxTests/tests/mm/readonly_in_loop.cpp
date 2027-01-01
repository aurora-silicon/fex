// A loop that reads read-only memory has to see it when another thread, or a signal handler, changes that memory. FEX loads such memory
// only once before the loop. All loads here have constant addresses, as it only does that for those.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <functional>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace {
// The size of a page is only known at runtime. Arm64 has at most 64 KiB, and the variables need fixed addresses on pages of their own.
constexpr size_t MaxPageSize = 65536;
struct alignas(MaxPageSize) Page {
  volatile uint32_t Value;
};
const size_t PageSize = sysconf(_SC_PAGESIZE);
// Not in .bss, so that all pages are of the same mapping.
Page Data {1};
Page Ready {1};
Page Faulting {1};

// Enough for a function to be translated with optimizations.
constexpr int WarmUp = 2000;
// Only ends a loop that misses the change. That takes a second or two.
constexpr uint32_t Limit = 1U << 30;

void Protect(Page& P, int Prot) {
  REQUIRE(PageSize <= MaxPageSize);
  REQUIRE(mprotect(&P, PageSize, Prot) == 0);
}

// FEX only moves a load out of a loop that starts after the entry of its translated code, and leaving a loop can make it translate the start
// of the loop on its own. So each test case has its own copy of these functions, and they start with an instruction that isn't in the loop.

// Each of these returns the value of Data from the same round that has found Ready set.
template<int Case>
__attribute__((noinline)) uint32_t WaitReadyGPR(uint32_t Count) {
  uint32_t Result;
  asm volatile(R"(
    mov edx, %[Case]
  2:
    mov edx, %[Ready]
    mov %[Result], %[Data]
    test edx, edx
    jne 3f
    dec %[Count]
    jne 2b
  3:
  )"
               : [Result] "=&r"(Result), [Count] "+r"(Count)
               : [Case] "i"(Case), [Ready] "m"(Ready.Value), [Data] "m"(Data.Value)
               : "edx", "cc", "memory");
  return Result;
}

template<int Case>
__attribute__((noinline)) uint32_t WaitReadyXMM(uint32_t Count) {
  uint32_t Result;
  asm volatile(R"(
    mov edx, %[Case]
  2:
    mov edx, %[Ready]
    movd xmm0, %[Data]
    test edx, edx
    jne 3f
    dec %[Count]
    jne 2b
  3:
    movd %[Result], xmm0
  )"
               : [Result] "=&r"(Result), [Count] "+r"(Count)
               : [Case] "i"(Case), [Ready] "m"(Ready.Value), [Data] "m"(Data.Value)
               : "edx", "xmm0", "cc", "memory");
  return Result;
}

// Waits until Data isn't Old. Returns what is left of Count. Reads Faulting in each round.
template<int Case>
__attribute__((noinline)) uint32_t WaitChange(uint32_t Old, uint32_t Count) {
  asm volatile(R"(
    mov edx, %[Case]
    movd xmm1, %[Old]
  2:
    mov edx, %[Faulting]
    movd xmm0, %[Data]
    pcmpeqd xmm0, xmm1
    movd edx, xmm0
    test edx, edx
    je 3f
    dec %[Count]
    jne 2b
  3:
  )"
               : [Count] "+r"(Count)
               : [Case] "i"(Case), [Old] "r"(Old), [Faulting] "m"(Faulting.Value), [Data] "m"(Data.Value)
               : "edx", "xmm0", "xmm1", "cc", "memory");
  return Count;
}

void MakeDataWritable() {
  mprotect(&Data, PageSize, PROT_READ | PROT_WRITE);
}

void TestReady(
  uint32_t (*Wait)(uint32_t), int Prot, uint32_t Rounds = 10, const std::function<void()>& MakeWritable = MakeDataWritable,
  const std::function<void()>& BeforeRound = [] {}) {
  for (uint32_t i = 1; i <= Rounds; ++i) {
    BeforeRound();
    Protect(Data, PROT_READ | PROT_WRITE);
    Data.Value = i;
    Protect(Data, Prot);
    Ready.Value = 0;
    for (int j = 0; j < WarmUp; ++j) {
      Wait(1);
    }

    std::atomic<bool> Started {};
    uint32_t Result {};
    std::thread Reader {[&] {
      Started = true;
      Result = Wait(Limit);
    }};
    while (!Started) {
      sched_yield();
    }
    usleep(2000);
    MakeWritable();
    Data.Value = i + 1;
    mprotect(&Data, PageSize, Prot);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    Ready.Value = 1;
    Reader.join();
    CHECK(Result == i + 1);
  }
}

template<int Case>
uint32_t WaitChangeWhile(auto&& Change) {
  Protect(Data, PROT_READ | PROT_WRITE);
  Data.Value = 1;
  Protect(Data, PROT_READ);
  for (int j = 0; j < WarmUp; ++j) {
    WaitChange<Case>(1, 1);
  }

  std::atomic<bool> Started {};
  uint32_t Left {};
  std::thread Reader {[&] {
    Started = true;
    Left = WaitChange<Case>(1, Limit);
  }};
  while (!Started) {
    sched_yield();
  }
  usleep(2000);
  Change();
  Reader.join();
  return Left;
}

void ChangeInHandler(int) {
  mprotect(&Data, PageSize, PROT_READ | PROT_WRITE);
  Data.Value = 2;
  mprotect(&Data, PageSize, PROT_READ);
  mprotect(&Faulting, PageSize, PROT_READ | PROT_WRITE);
}
} // namespace

TEST_CASE("read-only memory in a loop: changed before a flag, general purpose register") {
  TestReady(WaitReadyGPR<0>, PROT_READ);
}

TEST_CASE("read-only memory in a loop: changed before a flag, vector register") {
  TestReady(WaitReadyXMM<1>, PROT_READ);
}

TEST_CASE("read-only memory in a loop: executable") {
  TestReady(WaitReadyXMM<2>, PROT_READ | PROT_EXEC);
}

// The kernel often stops the reader in the middle of a round here, and lets the writer do everything before the reader goes on.
TEST_CASE("read-only memory in a loop: both threads on one processor") {
  struct Affinity {
    cpu_set_t Old;
    Affinity() {
      REQUIRE(sched_getaffinity(0, sizeof(Old), &Old) == 0);
    }
    // Also if a check in the test ends it early.
    ~Affinity() {
      sched_setaffinity(0, sizeof(Old), &Old);
    }
  } Restore;

  cpu_set_t One;
  CPU_ZERO(&One);
  CPU_SET(sched_getcpu(), &One);
  REQUIRE(sched_setaffinity(0, sizeof(One), &One) == 0);
  for (int i = 0; i < 5; ++i) {
    TestReady(WaitReadyXMM<3>, PROT_READ);
  }
}

// The one that comes second has to wait for the reader, too.
TEST_CASE("read-only memory in a loop: two threads make it writable") {
  constexpr int Rounds = 100;
  std::atomic<int> Started {};
  std::atomic<int> Finished {};
  // Stops and joins by itself, also if a check in TestReady ends the test early.
  std::jthread Other {[&](std::stop_token Stop) {
    for (int i = 1; i <= Rounds; ++i) {
      while (Started != i) {
        if (Stop.stop_requested()) {
          return;
        }
        sched_yield();
      }
      MakeDataWritable();
      Finished = i;
    }
  }};
  TestReady(
    WaitReadyXMM<7>, PROT_READ, Rounds,
    [&] {
      const int Round = ++Started;
      // So that each of them is the first one sometimes.
      for (volatile int i = 0; i < Round * 20; i = i + 1) {}
      MakeDataWritable();
    },
    [&] {
      // The other one can still be at it from the last round. It mustn't make the page writable after this round has protected it.
      while (Finished != Started) {
        sched_yield();
      }
    });
}

TEST_CASE("read-only memory in a loop: made writable and changed") {
  CHECK(WaitChangeWhile<4>([] {
          mprotect(&Data, PageSize, PROT_READ | PROT_WRITE);
          Data.Value = 2;
        }) != 0);
}

TEST_CASE("read-only memory in a loop: replaced by another mapping") {
  auto New = static_cast<uint32_t*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(New != MAP_FAILED);
  *New = 2;
  CHECK(WaitChangeWhile<5>([&] { CHECK(mremap(New, PageSize, PageSize, MREMAP_MAYMOVE | MREMAP_FIXED, &Data) == &Data); }) != 0);
}

TEST_CASE("read-only memory in a loop: changed by the handler of a fault in the loop") {
  Protect(Data, PROT_READ | PROT_WRITE);
  Data.Value = 1;
  Protect(Data, PROT_READ);
  for (int j = 0; j < WarmUp; ++j) {
    WaitChange<6>(1, 1);
  }

  struct sigaction Act {}, Old {};
  Act.sa_handler = ChangeInHandler;
  REQUIRE(sigaction(SIGSEGV, &Act, &Old) == 0);
  const bool Protected = mprotect(&Faulting, PageSize, PROT_NONE) == 0;
  const uint32_t Left = WaitChange<6>(1, Limit);
  REQUIRE(sigaction(SIGSEGV, &Old, nullptr) == 0);
  CHECK(Protected);
  CHECK(Left != 0);
}
