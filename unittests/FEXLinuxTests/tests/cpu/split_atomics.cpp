// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <atomic>
#include <cstdint>
#include <thread>

// While it exists, another thread changes these two bytes.
class BusyBytes final {
public:
  BusyBytes(uint8_t* First, uint8_t* Second)
    : Thread {[=, this] {
      while (!Stop) {
        __asm__ volatile("inc byte ptr [%0]; inc byte ptr [%1];" : : "r"(First), "r"(Second) : "memory", "cc");
      }
    }} {}
  ~BusyBytes() {
    Stop = true;
    Thread.join();
  }

private:
  std::atomic<bool> Stop {};
  std::thread Thread;
};

// ARM CPUs can't do an atomic across 16 bytes, so FEX emulates it with two stores.
TEST_CASE("lock cmpxchg of a word across 16 bytes, while another thread changes its upper byte") {
  alignas(64) static uint8_t Memory[32];
  auto Word = reinterpret_cast<uint16_t*>(Memory + 15);

  // Only this thread changes the lower byte. After a success, that has to be the new one.
  bool Lost {};
  int Successes {};
  {
    const BusyBytes Busy(Memory + 16, Memory + 17);
    for (int Tries = 0; Tries < 1'500'000 && !Lost; ++Tries) {
      uint16_t Expected = *const_cast<volatile uint16_t*>(Word);
      const uint8_t NewLower = Expected + 1;
      const uint16_t Desired = (Expected & 0xFF00) | NewLower;
      bool Success;
      __asm__ volatile("lock cmpxchg word ptr [%[Word]], %[Desired];"
                       "sete %[Success];"
                       : "+a"(Expected), [Success] "=q"(Success)
                       : [Word] "r"(Word), [Desired] "r"(Desired)
                       : "memory", "cc");
      Successes += Success;
      Lost = Success && *const_cast<volatile uint8_t*>(Memory + 15) != NewLower;
    }
  }
  CHECK_FALSE(Lost);
  CHECK(Successes > 0);
}

// Only the main thread changes the operand in these tests. The other one changes the bytes right beside it. The first one is in the same
// 8 bytes as the start of the operand, and the second one as its end.
TEST_CASE("lock add across 16 bytes, while another thread changes the bytes beside it") {
  alignas(64) static uint8_t Memory[32];
  const size_t Offset = GENERATE(13, 14, 15);
  // The first one rarely changes the bytes behind the 16, the other one always.
  const uint32_t Step = GENERATE(1, 0x0101'0101);
  auto Value = reinterpret_cast<uint32_t*>(Memory + Offset);
  *Value = 0;

  uint32_t Expected {};
  int WrongValues {};
  {
    const BusyBytes Neighbours(Memory + Offset - 1, Memory + Offset + sizeof(*Value));
    for (int i = 0; i < 200'000; ++i) {
      __asm__ volatile("lock add dword ptr [%0], %1;" : : "r"(Value), "r"(Step) : "memory", "cc");
      Expected += Step;
      const uint32_t Actual = *const_cast<volatile uint32_t*>(Value);
      WrongValues += Actual != Expected;
      Expected = Actual;
    }
  }
  CAPTURE(Offset, Step);
  CHECK(WrongValues == 0);
}

// Only the main thread changes the operand's lower half. So whatever the other thread does, that has to be right after each addition.
TEST_CASE("lock add across 16 bytes, while another thread changes the byte before it and its upper half") {
  alignas(64) static uint8_t Memory[32];
  auto Value = reinterpret_cast<uint32_t*>(Memory + 14);
  *Value = 0;

  uint16_t Expected {};
  int WrongValues {};
  {
    const BusyBytes Busy(Memory + 13, Memory + 16);
    for (int i = 0; i < 200'000; ++i) {
      __asm__ volatile("lock add dword ptr [%0], 0x01010101;" : : "r"(Value) : "memory", "cc");
      Expected += 0x0101;
      const uint16_t Actual = *reinterpret_cast<const volatile uint16_t*>(Memory + 14);
      WrongValues += Actual != Expected;
      Expected = Actual;
    }
  }
  CHECK(WrongValues == 0);
}

TEST_CASE("lock add across 16 bytes by two threads") {
  alignas(64) static uint8_t Memory[32];
  auto Value = reinterpret_cast<uint32_t*>(Memory + 14);
  *Value = 0;

  // Few enough that the upper half never changes. If it does, two threads can still use half of each other's result.
  constexpr uint32_t Additions = 30'000;
  const auto Add = [&] {
    for (uint32_t i = 0; i < Additions; ++i) {
      __asm__ volatile("lock add dword ptr [%0], 1;" : : "r"(Value) : "memory", "cc");
    }
  };
  std::thread Other {Add};
  Add();
  Other.join();
  CHECK(*Value == 2 * Additions);
}

template<typename T>
static void CompareExchangeBesideBusyBytes(size_t Offset) {
  alignas(64) static uint8_t Memory[32];
  auto Value = reinterpret_cast<T*>(Memory + Offset);
  *Value = 0;

  int WrongResults {};
  {
    const BusyBytes Neighbours(Memory + Offset - 1, Memory + Offset + sizeof(T));
    for (int i = 0; i < 200'000; ++i) {
      const T Old = i & 0xFF;
      const T New = (i + 1) & 0xFF;
      T Expected = Old;
      bool Success;
      __asm__ volatile("lock cmpxchg %[Value], %[New];"
                       "sete %[Success];"
                       : "+a"(Expected), [Success] "=q"(Success), [Value] "+m"(*Value)
                       : [New] "r"(New)
                       : "cc");
      WrongResults += !Success || *const_cast<volatile T*>(Value) != New;
      *const_cast<volatile T*>(Value) = New;
    }
  }
  CAPTURE(Offset, sizeof(T));
  CHECK(WrongResults == 0);
}

TEST_CASE("lock cmpxchg across 16 bytes, while another thread changes the bytes beside it") {
  CompareExchangeBesideBusyBytes<uint32_t>(13);
  CompareExchangeBesideBusyBytes<uint32_t>(14);
#ifdef __x86_64__
  CompareExchangeBesideBusyBytes<uint64_t>(12);
#endif
}
