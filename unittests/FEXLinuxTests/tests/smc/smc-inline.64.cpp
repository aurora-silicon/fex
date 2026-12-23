// Code on a page that FEX checks inline for self-modifying code.
//
// A page that keeps faulting on writes to its translated code is switched to inline checks: the page stays writable and the
// translation itself checks that its guest bytes are unchanged. Guest JITs such as .NET land there, as they write new code next
// to code that runs. These tests check that such code still sees every change, and that the checks don't make its translation
// much larger than the same code elsewhere. Size is read from FEX's own stats, so nothing is timed.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

// From FEXCore/Utils/SHMStats.h, which only ever appends to these. A guest can't include it, it would need FEX's arch defines.
struct StatsHeader {
  uint8_t Version;
  uint8_t AppType;
  uint16_t ThreadStatsSize;
  char FEXVersion[48];
  uint32_t Head;
};

constexpr size_t SMCCountOffset = 8 + 3 * 8;
constexpr size_t JITBytesOffset = 8 + 12 * 8;

static const uint8_t* MapStats() {
  char Path[64];
  snprintf(Path, sizeof(Path), "/dev/shm/fex-%d-stats", getpid());
  int FD = open(Path, O_RDONLY);
  if (FD == -1) {
    return nullptr;
  }
  struct stat Info {};
  fstat(FD, &Info);
  auto Stats = mmap(nullptr, Info.st_size, PROT_READ, MAP_SHARED, FD, 0);
  close(FD);
  return Stats == MAP_FAILED ? nullptr : static_cast<const uint8_t*>(Stats);
}

static uint64_t SumStat(const uint8_t* Stats, size_t StatOffset) {
  auto Header = reinterpret_cast<const StatsHeader*>(Stats);
  uint64_t Sum {};
  for (uint32_t Offset = std::atomic_ref(const_cast<uint32_t&>(Header->Head)).load(); Offset;) {
    auto Thread = Stats + Offset;
    Sum += std::atomic_ref(*const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(Thread + StatOffset))).load();
    Offset = std::atomic_ref(*const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(Thread))).load();
  }
  return Sum;
}

static uint8_t* NewCodePage() {
  auto Page = static_cast<uint8_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);
  memset(Page, 0xCC, 4096);
  return Page;
}

__attribute__((noinline)) static uint64_t Call(const uint8_t* Code, uint64_t Arg = 0) {
  return reinterpret_cast<uint64_t (*)(uint64_t)>(const_cast<uint8_t*>(Code))(Arg);
}

// mov eax, imm32; ret
static void WriteReturn(uint8_t* Code, uint32_t Value) {
  Code[0] = 0xB8;
  memcpy(Code + 1, &Value, 4);
  Code[5] = 0xC3;
}

// Rewrites code that ran until FEX switches the page to inline checks, which it does for a page that keeps faulting.
// Returns false if writes to the page still fault afterwards.
static bool MakeInlineChecked(const uint8_t* Stats, uint8_t* Page) {
  for (uint32_t i = 0; i < 8; ++i) {
    WriteReturn(Page, i);
    if (Call(Page) != i) {
      return false;
    }
  }
  const auto Faults = SumStat(Stats, SMCCountOffset);
  for (uint32_t i = 8; i < 12; ++i) {
    WriteReturn(Page, i);
    if (Call(Page) != i) {
      return false;
    }
  }
  return SumStat(Stats, SMCCountOffset) == Faults;
}

// 64 register-only instructions in one block. Which ones is random, so that FEX has to translate them in each run, even if its disk cache
// has the code of earlier runs. The size of the translation stays the same.
static size_t WriteStraightLine(uint8_t* Code) {
  uint64_t Random {};
  REQUIRE(getrandom(&Random, sizeof(Random), 0) == sizeof(Random));
  size_t Size = 0;
  for (int i = 0; i < 64; ++i) {
    // add rax, rcx or add rax, rbx
    Code[Size++] = 0x48;
    Code[Size++] = 0x01;
    Code[Size++] = (Random >> i) & 1 ? 0xC8 : 0xD8;
  }
  Code[Size++] = 0xC3;
  return Size;
}

static uint64_t TranslatedBytes(const uint8_t* Stats, const uint8_t* Code) {
  const auto Before = SumStat(Stats, JITBytesOffset);
  Call(Code);
  return SumStat(Stats, JITBytesOffset) - Before;
}

struct InlinePage {
  const uint8_t* Stats {};
  uint8_t* Page {};
  bool Ready {};

  InlinePage() {
    // CMake sets this for this test. Without it this isn't running under FEX's test harness.
    if (!getenv("FEX_PROFILESTATS") || !(Stats = MapStats())) {
      return;
    }
    Page = NewCodePage();
    Ready = MakeInlineChecked(Stats, Page);
  }
};

TEST_CASE("SMC inline: translation size") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  // The caller's own code is translated by now, so only the new function counts.
  auto Normal = NewCodePage();
  WriteReturn(Normal + 2048, 0);
  Call(Normal + 2048);

  WriteStraightLine(Normal);
  WriteStraightLine(Inline.Page + 1024);
  const auto NormalBytes = TranslatedBytes(Inline.Stats, Normal);
  const auto InlineBytes = TranslatedBytes(Inline.Stats, Inline.Page + 1024);

  INFO("Host bytes for 64 register instructions: " << NormalBytes << " on a normal page, " << InlineBytes << " with inline checks");
  REQUIRE(NormalBytes != 0);
  CHECK(InlineBytes < 3 * NormalBytes);
}

TEST_CASE("SMC inline: store to a later instruction of the same block") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x99, // mov byte [rip + 1], 0x99: the first immediate byte of the next instruction
    0xB8, 0x11, 0x22, 0x33, 0x44,             // mov eax, 0x44332211
    0xC3,                                     // ret
  };
  for (int i = 0; i < 4; ++i) {
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code) == 0x44332299);
  }
}

TEST_CASE("SMC inline: store through a register to a later instruction of the same block") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0x48, 0x8D, 0x0D, 0x07, 0x00, 0x00, 0x00, // lea rcx, [rip + 7]: the immediate of the mov eax below
    0xC7, 0x01, 0x78, 0x56, 0x34, 0x12,       // mov dword [rcx], 0x12345678
    0xB8, 0x11, 0x22, 0x33, 0x44,             // mov eax, 0x44332211
    0xC3,                                     // ret
  };
  for (int i = 0; i < 4; ++i) {
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code) == 0x12345678);
  }
}

TEST_CASE("SMC inline: flags stay when the next instruction changes") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0x83, 0xFF, 0x05,                         // cmp edi, 5
    0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x99, // mov byte [rip + 1], 0x99: the first immediate byte of the next instruction
    0xB9, 0x11, 0x22, 0x33, 0x44,             // mov ecx, 0x44332211
    0x9C,                                     // pushfq
    0x58,                                     // pop rax
    0x25, 0xD5, 0x08, 0x00, 0x00,             // and eax, 0x8D5: CF, PF, AF, ZF, SF and OF
    0x48, 0xC1, 0xE1, 0x20,                   // shl rcx, 32
    0x48, 0x09, 0xC8,                         // or rax, rcx
    0xC3,                                     // ret
  };
  for (const uint32_t Value : {5U, 0U, 4U, 8U, 0x15U, 0x80000000U, 0x80000005U, 0xFFFFFFFFU}) {
    uint64_t Expected {};
    // LEA doesn't change flags. The compiler can have values below the stack pointer.
    __asm__ volatile("lea rsp, [rsp - 128]; cmp %1, 5; pushfq; pop %0; lea rsp, [rsp + 128]" : "=&r"(Expected) : "r"(Value) : "cc");
    Expected = (Expected & 0x8D5) | 0x4433229900000000UL;
    for (int i = 0; i < 2; ++i) {
      memcpy(Code, Original, sizeof(Original));
      INFO("cmp " << Value << ", 5");
      CHECK(Call(Code, Value) == Expected);
    }
  }
}

TEST_CASE("SMC inline: PF and AF stay when the next instruction, which writes them, changes") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0x83, 0xFF, 0x05,                                           // cmp edi, 5
    0xC7, 0x44, 0x24, 0xF0, 0x01, 0x00, 0x00, 0x00,             // mov dword [rsp - 16], 1: FEX uses the same constant for the PF of popcnt
    0xC7, 0x05, 0x00, 0x00, 0x00, 0x00, 0x9C, 0x58, 0x90, 0x90, // mov dword [rip], 0x9090589C: pushfq; pop rax; nop; nop
    0xF3, 0x0F, 0xB8, 0xCF,                                     // popcnt ecx, edi
    0x25, 0xD5, 0x08, 0x00, 0x00,                               // and eax, 0x8D5: CF, PF, AF, ZF, SF and OF
    0xC3,                                                       // ret
  };
  for (const uint32_t Value : {5U, 0U, 4U, 8U, 0x15U, 0x80000005U}) {
    uint64_t Expected {};
    __asm__ volatile("lea rsp, [rsp - 128]; cmp %1, 5; pushfq; pop %0; lea rsp, [rsp + 128]" : "=&r"(Expected) : "r"(Value) : "cc");
    for (int i = 0; i < 2; ++i) {
      memcpy(Code, Original, sizeof(Original));
      INFO("cmp " << Value << ", 5");
      CHECK(Call(Code, Value) == (Expected & 0x8D5));
    }
  }
}

TEST_CASE("SMC inline: MMX and SSE registers stay when the next instruction changes") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0x0F, 0x6E, 0xC7,                         // movd mm0, edi
    0x66, 0x0F, 0x6E, 0xCF,                   // movd xmm1, edi
    0x0F, 0xFE, 0xC0,                         // paddd mm0, mm0
    0x66, 0x0F, 0xFE, 0xC9,                   // paddd xmm1, xmm1
    0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x99, // mov byte [rip + 1], 0x99: the first immediate byte of the next instruction
    0xB9, 0x11, 0x22, 0x33, 0x44,             // mov ecx, 0x44332211
    0x0F, 0x7E, 0xC0,                         // movd eax, mm0
    0x66, 0x0F, 0x7E, 0xCA,                   // movd edx, xmm1
    0x0F, 0x77,                               // emms
    0x01, 0xD0,                               // add eax, edx
    0x48, 0xC1, 0xE1, 0x20,                   // shl rcx, 32
    0x48, 0x09, 0xC8,                         // or rax, rcx
    0xC3,                                     // ret
  };
  for (uint32_t i = 1; i < 5; ++i) {
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code, i) == (0x4433229900000000UL | (4 * i)));
  }
}

TEST_CASE("SMC inline: upper halves of YMM registers stay when the next instruction changes") {
  if (!__builtin_cpu_supports("avx")) {
    SUCCEED("Needs AVX");
    return;
  }
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0xC5, 0xFE, 0x6F, 0x0F,                   // vmovdqu ymm1, [rdi]
    0xC5, 0xF4, 0x58, 0xD1,                   // vaddps ymm2, ymm1, ymm1
    0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x99, // mov byte [rip + 1], 0x99: the first immediate byte of the next instruction
    0xB9, 0x11, 0x22, 0x33, 0x44,             // mov ecx, 0x44332211
    0xC5, 0xFE, 0x7F, 0x4F, 0x20,             // vmovdqu [rdi + 32], ymm1
    0xC5, 0xFE, 0x7F, 0x57, 0x40,             // vmovdqu [rdi + 64], ymm2
    0xC5, 0xF8, 0x77,                         // vzeroupper
    0x89, 0xC8,                               // mov eax, ecx
    0xC3,                                     // ret
  };
  for (int i = 1; i < 5; ++i) {
    // What the code loads, and then the two registers
    float Values[24] {};
    for (int j = 0; j < 8; ++j) {
      Values[j] = i * 10 + j;
    }
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code, reinterpret_cast<uint64_t>(Values)) == 0x44332299);
    for (int j = 0; j < 8; ++j) {
      INFO("element " << j);
      CHECK(Values[8 + j] == i * 10 + j);
      CHECK(Values[16 + j] == 2 * (i * 10 + j));
    }
  }
}

TEST_CASE("SMC inline: x87 stack stays when the next instruction changes") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 1024;
  const uint8_t Original[] = {
    0xD9, 0xE8,                               // fld1
    0xD9, 0xE8,                               // fld1
    0xD9, 0xE8,                               // fld1
    0xDE, 0xC1,                               // faddp st1: 2, 1
    0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x99, // mov byte [rip + 1], 0x99: the first immediate byte of the next instruction
    0xB9, 0x11, 0x22, 0x33, 0x44,             // mov ecx, 0x44332211
    0xD8, 0xC0,                               // fadd st0, st0: 4, 1
    0xDE, 0xE9,                               // fsubp st1: 1 - 4
    0xD9, 0xE0,                               // fchs
    0xDF, 0x7C, 0x24, 0xF8,                   // fistp qword [rsp - 8]
    0x48, 0x8B, 0x44, 0x24, 0xF8,             // mov rax, [rsp - 8]
    0x48, 0xC1, 0xE1, 0x20,                   // shl rcx, 32
    0x48, 0x09, 0xC8,                         // or rax, rcx
    0xC3,                                     // ret
  };
  for (int i = 0; i < 4; ++i) {
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code) == 0x4433229900000003UL);
  }
}

TEST_CASE("SMC inline: implicit store to a later instruction of the same block") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  // push writes 8 bytes below the stack pointer: point it at the end of the immediate and the nops after it.
  auto Code = Inline.Page + 2048;
  const uint8_t Original[] = {
    0x49, 0x89, 0xE3,                                           // mov r11, rsp
    0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x90, 0x90, 0x90, 0x90, // mov rax, 0x9090909055667788
    0x48, 0x8D, 0x25, 0x0D, 0x00, 0x00, 0x00,                   // lea rsp, [rip + 13]: the ret below
    0x50,                                                       // push rax
    0x4C, 0x89, 0xDC,                                           // mov rsp, r11
    0xB8, 0x11, 0x22, 0x33, 0x44,                               // mov eax, 0x44332211
    0x90, 0x90, 0x90, 0x90,                                     // nop
    0xC3,                                                       // ret
  };
  for (int i = 0; i < 4; ++i) {
    memcpy(Code, Original, sizeof(Original));
    CHECK(Call(Code) == 0x55667788);
  }
}

TEST_CASE("SMC inline: loop sees another thread's change") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  auto Code = Inline.Page + 3072;
  const uint8_t Loop[] = {
    0x89, 0xF9,                   // mov ecx, edi
    0xB8, 0x00, 0x00, 0x00, 0x00, // loop: mov eax, 0
    0x85, 0xC0,                   // test eax, eax
    0x75, 0x04,                   // jnz done
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xF3,                   // jnz loop
    0xC3,                         // done: ret
  };
  memcpy(Code, Loop, sizeof(Loop));

  std::atomic<bool> Started {};
  std::thread Writer([&] {
    while (!Started.load()) {
    }
    usleep(10000);
    const uint32_t One = 1;
    memcpy(Code + 3, &One, sizeof(One));
  });
  Started.store(true);
  // Runs out after a few seconds if the change is never seen.
  const auto Result = Call(Code, 0x7FFFFFFF);
  Writer.join();
  CHECK(Result == 1);
}

TEST_CASE("SMC inline: SERIALIZE sees another thread's change") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  // One block without branches: wait inside a single instruction until the other thread has changed the code after it, then
  // serialize, as x86 requires before running code another thread changed.
  auto Code = Inline.Page + 3584;
  const uint8_t Wait[] = {
    0xB0, 0x5A,                   // mov al, 0x5A
    0x48, 0x89, 0xF1,             // mov rcx, rsi
    0xF2, 0xAE,                   // repne scasb: finds the marker the other thread writes after changing the code
    0x0F, 0x01, 0xE8,             // serialize
    0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax, 0
    0x01, 0xC8,                   // add eax, ecx: 1 left to scan if the marker was found
    0xC3,                         // ret
  };
  memcpy(Code, Wait, sizeof(Wait));

  // Long enough that the other thread writes the marker before the scan gets there.
  const size_t Size = 64 * 1024 * 1024;
  auto Buffer = static_cast<uint8_t*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Buffer != MAP_FAILED);

  std::atomic<bool> Started {};
  std::thread Writer([&] {
    while (!Started.load()) {
    }
    const uint32_t One = 1;
    memcpy(Code + 11, &One, sizeof(One));
    std::atomic_ref(Buffer[Size - 2]).store(0x5A, std::memory_order_release);
  });
  Started.store(true);
  const auto Result = reinterpret_cast<uint64_t (*)(uint8_t*, uint64_t)>(Code)(Buffer, Size);
  Writer.join();
  munmap(Buffer, Size);
  CHECK(Result == 2);
}

TEST_CASE("SMC inline: a thread enters a function again that another thread has changed") {
  InlinePage Inline;
  if (!Inline.Stats) {
    SUCCEED("Needs FEX's stats");
    return;
  }
  REQUIRE(Inline.Ready);

  for (uint32_t Round = 0; Round < 4; ++Round) {
    auto Function = Inline.Page + 1024 + Round * 64;
    auto Writer = Function + 32;
    // call Writer; mov eax, imm32; ret
    const uint8_t Code[] = {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3};
    memcpy(Function, Code, sizeof(Code));
    // mov [rip - 32], edi: the imm32 above; ret
    const uint8_t Write[] = {0x89, 0x3D, 0xE0, 0xFF, 0xFF, 0xFF, 0xC3};
    memcpy(Writer, Write, sizeof(Write));

    std::atomic<uint32_t> Step {};
    uint64_t First {}, Last {};
    std::thread Other([&] {
      First = Call(Function, 1);
      Step.store(1);
      while (Step.load() != 2) {
        std::this_thread::yield();
      }
      Last = Call(Function, 3);
    });
    while (Step.load() != 1) {
      std::this_thread::yield();
    }

    // Often enough to have the function translated once more, while the other thread may still have the first translation. The change
    // comes when this thread has left the start of the function, and it doesn't run that again.
    uint32_t Wrong {};
    for (uint32_t i = 0; i < 2000; ++i) {
      Wrong += Call(Function, 1) != 1;
    }
    CHECK(Wrong == 0);
    CHECK(Call(Function, 2) == 2);

    // The other thread would never return if it only found its old translation again and again.
    alarm(20);
    Step.store(2);
    Other.join();
    alarm(0);
    CHECK(First == 1);
    CHECK(Last == 3);
  }
}
