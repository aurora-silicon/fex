// SPDX-License-Identifier: MIT
// Results of vDSO functions in a page with code.
//
// FEX write-protects a page while it has translated code. A store of the program or of the vDSO faults there and FEX makes the page
// writable. But for some clocks, and for getrandom() without a state, the vDSO makes a system call. Then the kernel stores the result, and
// for a protected page it returns EFAULT.

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <link.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <time.h>

namespace {
constexpr size_t PageSize = 4096;

// The structures of the vDSO, independent of the size of time_t in libc
struct Time {
  long Seconds;
  long Fraction;
};

struct Time64 {
  int64_t Seconds;
  int64_t Fraction;
};

struct CPUAndNode {
  uint32_t CPU;
  uint32_t Node;
};

struct RandomBytes {
  uint8_t Bytes[16];
};

// Not libc's functions, as they make system calls of their own if something is missing in the vDSO.
template<typename Function>
Function Find(const char* Name) {
  const auto Base = reinterpret_cast<const uint8_t*>(getauxval(AT_SYSINFO_EHDR));
  INFO(Name);
  REQUIRE(Base != nullptr);
  const auto Header = reinterpret_cast<const ElfW(Ehdr)*>(Base);
  const auto Sections = reinterpret_cast<const ElfW(Shdr)*>(Base + Header->e_shoff);
  for (size_t i = 0; i < Header->e_shnum; ++i) {
    if (Sections[i].sh_type != SHT_DYNSYM) {
      continue;
    }
    const auto Symbols = reinterpret_cast<const ElfW(Sym)*>(Base + Sections[i].sh_offset);
    const auto Names = reinterpret_cast<const char*>(Base + Sections[Sections[i].sh_link].sh_offset);
    for (size_t j = 0; j < Sections[i].sh_size / sizeof(ElfW(Sym)); ++j) {
      if (Symbols[j].st_shndx != SHN_UNDEF && strcmp(Names + Symbols[j].st_name, Name) == 0) {
        return reinterpret_cast<Function>(reinterpret_cast<uintptr_t>(Base) + Symbols[j].st_value);
      }
    }
  }

  FAIL("Not in the vDSO");
  return nullptr;
}

void* Map(int Protection) {
  void* Memory = mmap(nullptr, PageSize * 2, Protection, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Memory != MAP_FAILED);
  return Memory;
}

// Has a vDSO function store its result in a page whose code ran just before. Call gets the address and returns 0 if the function did.
template<typename Result, typename Function>
void CheckResultNextToCode(Function&& Call) {
  static constexpr uint8_t Code[] = {
    0xb8, 0x2a, 0x00, 0x00, 0x00, // mov eax, 42
    0xc3,                         // ret
  };
  static constexpr uint32_t NotWritten = 0xcccccccc;

  struct {
    size_t Offset;
    bool CodeInFirstPage;
    bool CodeInSecondPage;
  } const Layouts[] = {
    {PageSize / 2, true, false},
    // Half of the result is in the second page
    {PageSize - sizeof(Result) / 2, true, true},
    {PageSize - sizeof(Result) / 2, false, true},
  };

  for (const auto& Layout : Layouts) {
    // Not unmapped at the end. FEX stops protecting a page with many writes, so each layout needs pages that weren't used before.
    const auto Memory = static_cast<uint8_t*>(Map(PROT_READ | PROT_WRITE | PROT_EXEC));
    const auto Address = Memory + Layout.Offset;

    const auto RunCode = [&] {
      if (Layout.CodeInFirstPage) {
        CHECK(reinterpret_cast<int (*)()>(Memory)() == 42);
      }
      if (Layout.CodeInSecondPage) {
        CHECK(reinterpret_cast<int (*)()>(Memory + PageSize * 2 - sizeof(Code))() == 42);
      }
    };

    memcpy(Memory, Code, sizeof(Code));
    memcpy(Memory + PageSize * 2 - sizeof(Code), Code, sizeof(Code));

    // The second time the page was writable in between
    for (int Round = 0; Round < 2; ++Round) {
      CAPTURE(Layout.Offset, Layout.CodeInFirstPage, Layout.CodeInSecondPage, Round);

      memset(Address, 0xcc, sizeof(Result));
      RunCode();
      CHECK(Call(reinterpret_cast<Result*>(Address)) == 0);

      uint32_t Words[sizeof(Result) / sizeof(uint32_t)];
      memcpy(Words, Address, sizeof(Words));
      for (const auto Word : Words) {
        CHECK(Word != NotWritten);
      }
      RunCode();
    }
  }
}

constexpr clockid_t Clocks[] = {
  // The vDSO reads these itself
  CLOCK_REALTIME,
  CLOCK_MONOTONIC,
  // System calls
  CLOCK_PROCESS_CPUTIME_ID,
  CLOCK_THREAD_CPUTIME_ID,
};
} // namespace

TEST_CASE("vDSO: time next to code") {
  const auto Function = Find<long (*)(long*)>("__vdso_time");
  CheckResultNextToCode<long>([&](long* Result) {
    const long Seconds = Function(Result);
    return Seconds > 0 && Seconds == *Result ? 0 : -1;
  });
}

TEST_CASE("vDSO: gettimeofday next to code") {
  const auto Function = Find<int (*)(Time*, void*)>("__vdso_gettimeofday");
  CheckResultNextToCode<Time>([&](Time* Result) { return Function(Result, nullptr); });
}

TEST_CASE("vDSO: clock_gettime next to code") {
  const auto Function = Find<int (*)(clockid_t, Time*)>("__vdso_clock_gettime");
  for (const auto Clock : Clocks) {
    CAPTURE(Clock);
    CheckResultNextToCode<Time>([&](Time* Result) { return Function(Clock, Result); });
  }
}

TEST_CASE("vDSO: clock_getres next to code") {
  const auto Function = Find<int (*)(clockid_t, Time*)>("__vdso_clock_getres");
  for (const auto Clock : Clocks) {
    CAPTURE(Clock);
    CheckResultNextToCode<Time>([&](Time* Result) { return Function(Clock, Result); });
  }
}

TEST_CASE("vDSO: getcpu next to code") {
  const auto Function = Find<int (*)(uint32_t*, uint32_t*, void*)>("__vdso_getcpu");
  CheckResultNextToCode<CPUAndNode>([&](CPUAndNode* Result) { return Function(&Result->CPU, &Result->Node, nullptr); });
  CheckResultNextToCode<uint32_t>([&](uint32_t* Result) { return Function(Result, nullptr, nullptr); });
  CheckResultNextToCode<uint32_t>([&](uint32_t* Result) { return Function(nullptr, Result, nullptr); });
}

#ifdef __x86_64__
TEST_CASE("vDSO: getrandom next to code") {
  const auto Function = Find<ssize_t (*)(void*, size_t, unsigned int, void*, size_t)>("__vdso_getrandom");
  // Without a state it makes a system call
  CheckResultNextToCode<RandomBytes>([&](RandomBytes* Result) {
    const auto Size = Function(Result, sizeof(*Result), 0, nullptr, 0);
    return Size == sizeof(*Result) ? 0 : static_cast<int>(Size);
  });
}
#else
TEST_CASE("vDSO: clock_gettime64 next to code") {
  const auto Function = Find<int (*)(clockid_t, Time64*)>("__vdso_clock_gettime64");
  for (const auto Clock : Clocks) {
    CAPTURE(Clock);
    CheckResultNextToCode<Time64>([&](Time64* Result) { return Function(Clock, Result); });
  }
}

TEST_CASE("vDSO: clock_getres_time64 next to code") {
  const auto Function = Find<int (*)(clockid_t, Time64*)>("__vdso_clock_getres_time64");
  for (const auto Clock : Clocks) {
    CAPTURE(Clock);
    CheckResultNextToCode<Time64>([&](Time64* Result) { return Function(Clock, Result); });
  }
}
#endif

TEST_CASE("vDSO: Memory that can't be written") {
#ifdef __x86_64__
  const auto Function = Find<int (*)(clockid_t, Time64*)>("__vdso_clock_gettime");
#else
  const auto Function = Find<int (*)(clockid_t, Time64*)>("__vdso_clock_gettime64");
#endif
  for (const int Protection : {PROT_NONE, PROT_READ, PROT_READ | PROT_EXEC}) {
    CAPTURE(Protection);
    CHECK(Function(CLOCK_PROCESS_CPUTIME_ID, static_cast<Time64*>(Map(Protection))) == -EFAULT);
  }
}
