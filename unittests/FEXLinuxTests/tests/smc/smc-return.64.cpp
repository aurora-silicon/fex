// A function changes the code that it returns to.
//
// FEX keeps a stack with the host addresses that guest calls return to. When it drops translated code, it has to empty that stack, or
// a return ends up in the old translation. A thread can be in code that it never looked up: another thread linked a direct jump to it.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#include <sys/mman.h>

namespace {
constexpr size_t PAGE = 4096;

struct Code {
  // Jumps to Callee. That is on a lower address, where a translation never continues, so the two are linked.
  uint8_t* Jump;
  // Calls the function in the first argument with the second argument, and returns Value
  uint8_t* Callee;
  uint32_t* Value;
  uint8_t* Pages;

  Code() {
    Pages = static_cast<uint8_t*>(mmap(nullptr, 8 * PAGE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Pages != MAP_FAILED);
    memset(Pages, 0xCC, 8 * PAGE);

    // Starts at 3, so that Value is aligned
    Callee = Pages + 1024 + 3;
    const uint8_t CalleeCode[] = {
      0x48, 0x89, 0xF8,             // mov rax, rdi
      0x48, 0x89, 0xF7,             // mov rdi, rsi
      0x48, 0x83, 0xEC, 0x08,       // sub rsp, 8
      0xFF, 0xD0,                   // call rax
      0x48, 0x83, 0xC4, 0x08,       // add rsp, 8
      0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
      0xC3,                         // ret
    };
    memcpy(Callee, CalleeCode, sizeof(CalleeCode));
    Value = reinterpret_cast<uint32_t*>(Callee + 17);
    REQUIRE(reinterpret_cast<uintptr_t>(Value) % alignof(uint32_t) == 0);

    Jump = Pages + 6 * PAGE;
    const auto Offset = static_cast<int32_t>(Callee - (Jump + 5));
    Jump[0] = 0xE9;
    memcpy(Jump + 1, &Offset, sizeof(Offset));
  }

  ~Code() {
    munmap(Pages, 8 * PAGE);
  }

  using Function = void (*)(Code*);
  __attribute__((noinline)) uint32_t Run(Function Fn) {
    return reinterpret_cast<uint32_t (*)(Function, Code*)>(Jump)(Fn, this);
  }

  // Runs it in another thread, which links the jump
  void RunElsewhere() {
    uint32_t Result = 0;
    std::thread Thread([&] {
      for (int i = 0; i < 100; ++i) {
        Result += Run([](Code*) { });
      }
    });
    Thread.join();
    CHECK(Result == 100);
  }

  void Write(uint32_t NewValue) {
    std::atomic_ref(*Value).store(NewValue);
  }
};

void Serialize() {
  uint32_t Leaf {}, Subleaf {}, EBX, EDX;
  __asm volatile("cpuid" : "+a"(Leaf), "=b"(EBX), "+c"(Subleaf), "=d"(EDX));
}
} // namespace

TEST_CASE("SMC return: a function writes the code it returns to") {
  Code Test;
  Test.RunElsewhere();
  auto Result = Test.Run([](Code* Self) { Self->Write(2); });
  CHECK(Result == 2);
  Result = Test.Run([](Code* Self) { Self->Write(3); });
  CHECK(Result == 3);
  Result = Test.Run([](Code*) { });
  CHECK(Result == 3);
}

TEST_CASE("SMC return: a function writes the code it returns to while that isn't executable") {
  Code Test;
  Test.RunElsewhere();
  const auto Result = Test.Run([](Code* Self) {
    mprotect(Self->Pages, PAGE, PROT_READ | PROT_WRITE);
    Self->Write(2);
    mprotect(Self->Pages, PAGE, PROT_READ | PROT_EXEC);
  });
  CHECK(Result == 2);
}

TEST_CASE("SMC return: another thread writes the code a function returns to") {
  Code Test;
  Test.RunElsewhere();
  const auto Result = Test.Run([](Code* Self) {
    std::thread([Self] { Self->Write(2); }).join();
    // As x86 requires before running code another thread changed
    Serialize();
  });
  CHECK(Result == 2);
}

TEST_CASE("SMC return: another thread writes code while this one is in front of a call in it") {
  // The translation is dropped while this thread runs it. The call comes after that, and returns to code that changed.
  auto Page = static_cast<uint8_t*>(mmap(nullptr, PAGE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);
  // Starts at 1, so that the value is aligned
  const auto Function = Page + 1024 + 1;
  const uint8_t FunctionCode[] = {
    0x48, 0x89, 0xF8,                   // mov rax, rdi
    0x48, 0x89, 0xF7,                   // mov rdi, rsi
    0x48, 0x83, 0xEC, 0x08,             // sub rsp, 8
    0xC7, 0x02, 0x01, 0x00, 0x00, 0x00, // mov dword ptr [rdx], 1
    0xF3, 0x90,                         // pause
    0x83, 0x7A, 0x04, 0x00,             // cmp dword ptr [rdx + 4], 0
    0x74, 0xF8,                         // je -8
    0xFF, 0xD0,                         // call rax
    0x48, 0x83, 0xC4, 0x08,             // add rsp, 8
    0xB8, 0x01, 0x00, 0x00, 0x00,       // mov eax, 1
    0xC3,                               // ret
  };
  memcpy(Function, FunctionCode, sizeof(FunctionCode));
  const auto Value = reinterpret_cast<uint32_t*>(Function + 31);
  REQUIRE(reinterpret_cast<uintptr_t>(Value) % alignof(uint32_t) == 0);

  struct {
    std::atomic<uint32_t> Waiting;
    std::atomic<uint32_t> Written;
  } Flags {};
  std::thread Writer([&] {
    while (!Flags.Waiting.load()) { }
    std::atomic_ref(*Value).store(2);
    Flags.Written.store(1);
  });
  const auto Run = reinterpret_cast<uint32_t (*)(void (*)(void*), void*, void*)>(Function);
  // It serializes after it saw that the code was written. So the code after the call has to be the new one.
  const auto Result = Run([](void*) { Serialize(); }, nullptr, &Flags);
  Writer.join();
  CHECK(Result == 2);
  munmap(Page, PAGE);
}

TEST_CASE("SMC return: a function writes the code it returns to after the program has locked its memory") {
  // This also locks FEX's memory, which FEX then can't clear with MADV_DONTNEED. MCL_ONFAULT, because FEX reserves a lot that it doesn't use.
  Code Test;
  Test.RunElsewhere();
  if (mlockall(MCL_CURRENT | MCL_ONFAULT) != 0) {
    SKIP("Not allowed to lock all memory");
  }
  auto Result = Test.Run([](Code* Self) { Self->Write(2); });
  CHECK(Result == 2);
  Result = Test.Run([](Code* Self) { Self->Write(3); });
  CHECK(Result == 3);
  munlockall();
}
