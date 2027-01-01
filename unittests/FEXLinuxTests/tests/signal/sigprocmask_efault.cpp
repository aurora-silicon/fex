#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
constexpr size_t HalfSize = 64 * 1024;
constexpr uint64_t USR1 = 1ULL << (SIGUSR1 - 1);
constexpr uint64_t USR2 = 1ULL << (SIGUSR2 - 1);

// The system call itself, with the kernel's 64-bit mask. Returns 0 or the error.
int ProcMask(int how, const void* set, void* oldset) {
  return ::syscall(SYS_rt_sigprocmask, how, set, oldset, sizeof(uint64_t)) == -1 ? errno : 0;
}

uint64_t CurrentMask() {
  uint64_t Mask {};
  REQUIRE(ProcMask(SIG_BLOCK, nullptr, &Mask) == 0);
  return Mask;
}

// Memory with an inaccessible second half
uint8_t* MapWithHole() {
  auto Memory = static_cast<uint8_t*>(::mmap(nullptr, HalfSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Memory != MAP_FAILED);
  REQUIRE(::mprotect(Memory + HalfSize, HalfSize, PROT_NONE) == 0);
  return Memory;
}

volatile sig_atomic_t Calls;
} // namespace

// Abseil's AddressIsReadable() does this. An invalid "how" makes sure that the mask never changes.
TEST_CASE("rt_sigprocmask - probe for readable memory") {
  uint8_t* Memory = MapWithHole();
  uint8_t* Hole = Memory + HalfSize;

  CHECK(ProcMask(~0, Memory, nullptr) == EINVAL);
  CHECK(ProcMask(~0, Hole - 8, nullptr) == EINVAL);
  CHECK(ProcMask(~0, Hole, nullptr) == EFAULT);
  CHECK(ProcMask(~0, Hole - 4, nullptr) == EFAULT);
  CHECK(ProcMask(~0, reinterpret_cast<void*>(8), nullptr) == EFAULT);
  // Without a set, "how" doesn't matter
  CHECK(ProcMask(~0, nullptr, nullptr) == 0);
}

TEST_CASE("rt_sigprocmask - unreadable set") {
  uint8_t* Hole = MapWithHole() + HalfSize;
  const uint64_t Before = CurrentMask();

  for (int How : {SIG_BLOCK, SIG_UNBLOCK, SIG_SETMASK}) {
    CAPTURE(How);
    uint64_t Old = 0x1234;
    CHECK(ProcMask(How, Hole, &Old) == EFAULT);
    CHECK(Old == 0x1234);
    CHECK(CurrentMask() == Before);
  }
}

TEST_CASE("rt_sigprocmask - oldset that can't be written") {
  uint8_t* Hole = MapWithHole() + HalfSize;
  auto ReadOnly = ::mmap(nullptr, HalfSize, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(ReadOnly != MAP_FAILED);

  CHECK(ProcMask(SIG_BLOCK, nullptr, Hole) == EFAULT);
  CHECK(ProcMask(SIG_BLOCK, nullptr, ReadOnly) == EFAULT);

  // The new mask stays
  REQUIRE(ProcMask(SIG_SETMASK, &USR2, nullptr) == 0);
  CHECK(ProcMask(SIG_SETMASK, &USR1, Hole) == EFAULT);
  CHECK(CurrentMask() == USR1);

  // So a signal that it allows arrives
  REQUIRE(::signal(SIGUSR1, [](int) { Calls = Calls + 1; }) != SIG_ERR);
  REQUIRE(::raise(SIGUSR1) == 0);
  CHECK(Calls == 0);
  CHECK(ProcMask(SIG_UNBLOCK, &USR1, Hole) == EFAULT);
  CHECK(Calls == 1);
  CHECK(CurrentMask() == 0);
}

TEST_CASE("rt_sigprocmask - same memory for set and oldset") {
  REQUIRE(ProcMask(SIG_SETMASK, &USR2, nullptr) == 0);
  uint64_t Mask = USR1;
  CHECK(ProcMask(SIG_SETMASK, &Mask, &Mask) == 0);
  CHECK(Mask == USR2);
  CHECK(CurrentMask() == USR1);
}
