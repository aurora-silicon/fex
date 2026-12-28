// What a signal handler does to the segment registers. A 64-bit signal frame has neither DS and ES nor the bases of FS and GS, so they
// stay as the handler has set them. A 32-bit frame has the selectors of all segments. The base comes from the descriptor, and the handler
// can change that as well.

#include <catch2/catch_test_macros.hpp>

#include <asm/ldt.h>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

#ifdef __x86_64__
#include <asm/prctl.h>
#include <sys/auxv.h>
#endif

namespace {
constexpr uintptr_t OldValue = 0x11111111;
constexpr uintptr_t NewValue = 0x22222222;

// The tests read the first value of a segment.
const uintptr_t OldSegment[] = {OldValue};
const uintptr_t NewSegment[] = {NewValue};

// A page that faults until the handler makes it readable. The one before it is always readable.
constexpr size_t PageSize = 65536;
uintptr_t* Page;

// The page is the segment, so changing the base is enough.
volatile bool PageIsSegment;
volatile int Signals;

void ProtectPage() {
  if (!Page) {
    void* Ptr = mmap(nullptr, 2 * PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    for (size_t i = 0; i < 2 * PageSize; i++) {
      static_cast<uint8_t*>(Ptr)[i] = i * 7;
    }
    Page = reinterpret_cast<uintptr_t*>(static_cast<uint8_t*>(Ptr) + PageSize);
    Page[0] = OldValue;
  }
  REQUIRE(mprotect(Page, PageSize, PROT_NONE) == 0);
  Signals = 0;
}

void UnprotectPage(int Signal) {
  Signals = Signals + 1;
  // If the page is the segment and there is a second fault, the new base had no effect. Don't let it fault forever.
  if (Signal == SIGSEGV && (!PageIsSegment || Signals > 1)) {
    mprotect(Page, PageSize, PROT_READ);
  }
}

void SetHandler(int Signal, void (*Handler)(int, siginfo_t*, void*)) {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(Signal, &Action, nullptr) == 0);
}

// FEX keeps the base of FS and GS in a register for the rest of a block. So these have to be inlined, to have several of them in one block.
[[gnu::always_inline]] inline uintptr_t ReadFS() {
  uintptr_t Value;
  __asm volatile("mov %0, fs:[0]" : "=r"(Value) : : "memory");
  return Value;
}

[[gnu::always_inline]] inline void ReadPage() {
  [[maybe_unused]] uintptr_t Value;
  __asm volatile("mov %0, [%1]" : "=r"(Value) : "r"(Page) : "memory");
}
} // namespace

#ifdef __x86_64__
namespace {
[[gnu::always_inline]] inline uintptr_t ReadGS() {
  uintptr_t Value;
  __asm volatile("mov %0, gs:[0]" : "=r"(Value) : : "memory");
  return Value;
}

// The functions of libc need FS. These work with any base.
long Syscall(long Number, long Arg1, long Arg2, long Arg3 = 0) {
  long Result;
  __asm volatile("syscall" : "=a"(Result) : "0"(Number), "D"(Arg1), "S"(Arg2), "d"(Arg3) : "memory", "cc", "rcx", "r11");
  return Result;
}

long SetBase(int Code, const uintptr_t* Segment) {
  return Syscall(SYS_arch_prctl, Code, reinterpret_cast<long>(Segment));
}

const uintptr_t* GetFSBase() {
  const uintptr_t* Segment;
  REQUIRE(Syscall(SYS_arch_prctl, ARCH_GET_FS, reinterpret_cast<long>(&Segment)) == 0);
  return Segment;
}

// ARCH_SET_FS or ARCH_SET_GS
volatile int HandlerCode;
volatile bool UseWRGSBASE;

[[gnu::no_stack_protector]] void Handler(int Signal, siginfo_t*, void*) {
  UnprotectPage(Signal);
  // This comes last, as it can change FS.
  if (UseWRGSBASE) {
    __asm volatile("wrgsbase %0" : : "r"(NewSegment));
  } else {
    SetBase(HandlerCode, NewSegment);
  }
}

// Reads from GS until there is the new value. If it never comes, this takes about a second.
uintptr_t WaitForNewGS() {
  uintptr_t Value;
  uint64_t Count = 1'000'000'000;
  __asm volatile(R"(
  2:
    mov %[Value], gs:[0]
    cmp %[Value], %[NewValue]
    je 3f
    dec %[Count]
    jnz 2b
  3:
  )"
                 : [Value] "=&r"(Value), [Count] "+r"(Count)
                 : [NewValue] "r"(NewValue)
                 : "memory", "cc");
  return Value;
}

uint16_t GetES() {
  uint16_t Selector;
  __asm volatile("mov %0, es" : "=r"(Selector));
  return Selector;
}

void SetES(uint16_t Selector) {
  __asm volatile("mov es, %0" : : "r"(Selector));
}

// The kernel's __USER_DS
constexpr uint16_t UserDS = 0x2b;
} // namespace

TEST_CASE("Signals: FS and GS keep the base from a handler") {
  SetHandler(SIGUSR1, Handler);
  SetHandler(SIGALRM, Handler);

  SECTION("GS") {
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
    REQUIRE(raise(SIGUSR1) == 0);
    CHECK(ReadGS() == NewValue);
  }

  SECTION("GS with WRGSBASE") {
    // HWCAP2_FSGSBASE
    if (getauxval(AT_HWCAP2) & (1 << 1)) {
      UseWRGSBASE = true;
      REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
      REQUIRE(raise(SIGUSR1) == 0);
      CHECK(ReadGS() == NewValue);
      UseWRGSBASE = false;
    }
  }

  SECTION("GS from a nested handler") {
    SetHandler(SIGUSR2, [](int, siginfo_t*, void*) { raise(SIGUSR1); });
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
    REQUIRE(raise(SIGUSR2) == 0);
    CHECK(ReadGS() == NewValue);
  }

  SECTION("GS in a loop") {
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
    const itimerval Timer {.it_interval = {}, .it_value = {.tv_sec = 0, .tv_usec = 10'000}};
    REQUIRE(setitimer(ITIMER_REAL, &Timer, nullptr) == 0);
    CHECK(WaitForNewGS() == NewValue);
  }

  SECTION("FS") {
    HandlerCode = ARCH_SET_FS;
    const auto OldFS = GetFSBase();
    const auto PID = getpid(), TID = gettid();
    // No libc from here until FS has its old base again
    Syscall(SYS_tgkill, PID, TID, SIGUSR1);
    const auto Value = ReadFS();
    SetBase(ARCH_SET_FS, OldFS);
    CHECK(Value == NewValue);
  }
}

TEST_CASE("Signals: ES keeps the selector from a handler") {
  SetHandler(SIGUSR1, [](int, siginfo_t*, void*) { SetES(UserDS); });
  SetES(0);
  REQUIRE(raise(SIGUSR1) == 0);
  CHECK(GetES() == UserDS);
  SetES(0);
}

TEST_CASE("Signals: a new base from a handler counts right after a fault") {
  SetHandler(SIGSEGV, Handler);
  ProtectPage();

  SECTION("GS") {
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
    ReadGS();
    ReadPage();
    const auto Value = ReadGS();
    CHECK(Value == NewValue);
  }

  SECTION("FS") {
    HandlerCode = ARCH_SET_FS;
    const auto OldFS = GetFSBase();
    ReadFS();
    ReadPage();
    // No libc from here until FS has its old base again
    const auto Value = ReadFS();
    SetBase(ARCH_SET_FS, OldFS);
    CHECK(Value == NewValue);
  }

  SECTION("GS after a fault in the middle of a copy") {
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, OldSegment) == 0);
    uint8_t Copy[128];
    const uint8_t* const Start = reinterpret_cast<uint8_t*>(Page) - sizeof(Copy) / 2;
    const uint8_t* Source = Start;
    uint8_t* Destination = Copy;
    size_t Size = sizeof(Copy);
    ReadGS();
    __asm volatile("rep movsb" : "+S"(Source), "+D"(Destination), "+c"(Size) : : "memory");
    const auto Value = ReadGS();
    CHECK(Value == NewValue);
    CHECK(memcmp(Copy, Start, sizeof(Copy)) == 0);
    CHECK(Source == Start + sizeof(Copy));
  }

  SECTION("the same base again") {
    // The block goes on then, and has not lost the x87 value.
    HandlerCode = ARCH_SET_GS;
    REQUIRE(SetBase(ARCH_SET_GS, NewSegment) == 0);
    const double Value = 3.5;
    double Result;
    [[maybe_unused]] uintptr_t Ignored;
    __asm volatile("fld qword ptr [%[Value]]; mov %[Ignored], [%[Page]]; fstp qword ptr [%[Result]]"
                   : [Ignored] "=&r"(Ignored)
                   : [Value] "r"(&Value), [Page] "r"(Page), [Result] "r"(&Result)
                   : "st", "memory");
    CHECK(Result == Value);
    CHECK(Signals == 1);
    CHECK(ReadGS() == NewValue);
  }

  SECTION("the access through GS faults") {
    HandlerCode = ARCH_SET_GS;
    PageIsSegment = true;
    REQUIRE(SetBase(ARCH_SET_GS, Page) == 0);
    CHECK(ReadGS() == NewValue);
    CHECK(Signals == 1);
    PageIsSegment = false;
  }
}
#else
namespace {
struct Descriptor {
  uint32_t Entry = -1;

  // The first call finds a free entry.
  long SetBase(const uintptr_t* Segment) {
    user_desc Desc {};
    Desc.entry_number = Entry;
    Desc.base_addr = reinterpret_cast<uintptr_t>(Segment);
    Desc.limit = 0xFFFFF;
    Desc.limit_in_pages = 1;
    Desc.seg_32bit = 1;
    Desc.useable = 1;
    const long Result = syscall(SYS_set_thread_area, &Desc);
    Entry = Desc.entry_number;
    return Result;
  }

  uint16_t Selector() const {
    return (Entry << 3) | 3;
  }
};

// FS starts with the first one. The second one always has the new segment.
Descriptor First, Second;

uint16_t GetFS() {
  uint16_t Selector;
  __asm volatile("mov %0, fs" : "=r"(Selector));
  return Selector;
}

void SetFS(uint16_t Selector) {
  __asm volatile("mov fs, %0" : : "r"(Selector));
}

// What the handler changes
enum class Change { Descriptor, SelectorInFrame, Register };
volatile Change HandlerChange;

void Handler(int Signal, siginfo_t*, void* Context) {
  UnprotectPage(Signal);
  switch (HandlerChange) {
  case Change::Descriptor: First.SetBase(NewSegment); break;
  case Change::SelectorInFrame: static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_FS] = Second.Selector(); break;
  case Change::Register: SetFS(Second.Selector()); break;
  }
}

void SetUp(Change NewChange, const uintptr_t* Segment) {
  HandlerChange = NewChange;
  REQUIRE(First.SetBase(Segment) == 0);
  REQUIRE(Second.SetBase(NewSegment) == 0);
  SetFS(First.Selector());
}
} // namespace

TEST_CASE("Signals: FS after a handler") {
  SetHandler(SIGUSR1, Handler);

  SECTION("the descriptor from the handler") {
    SetUp(Change::Descriptor, OldSegment);
    REQUIRE(raise(SIGUSR1) == 0);
    CHECK(ReadFS() == NewValue);
    CHECK(GetFS() == First.Selector());
  }

  SECTION("the selector in the frame") {
    SetUp(Change::SelectorInFrame, OldSegment);
    REQUIRE(raise(SIGUSR1) == 0);
    CHECK(ReadFS() == NewValue);
    CHECK(GetFS() == Second.Selector());
  }

  SECTION("not the selector that the handler had in FS") {
    SetUp(Change::Register, OldSegment);
    REQUIRE(raise(SIGUSR1) == 0);
    CHECK(ReadFS() == OldValue);
    CHECK(GetFS() == First.Selector());
  }

  SetFS(0);
}

TEST_CASE("Signals: a new base from a handler counts right after a fault") {
  SetHandler(SIGSEGV, Handler);
  ProtectPage();

  SECTION("the descriptor from the handler") {
    SetUp(Change::Descriptor, OldSegment);
    ReadFS();
    ReadPage();
    const auto Value = ReadFS();
    CHECK(Value == NewValue);
  }

  SECTION("the selector in the frame") {
    SetUp(Change::SelectorInFrame, OldSegment);
    ReadFS();
    ReadPage();
    const auto Value = ReadFS();
    CHECK(Value == NewValue);
  }

  SECTION("the access through FS faults") {
    SetUp(Change::Descriptor, Page);
    PageIsSegment = true;
    CHECK(ReadFS() == NewValue);
    CHECK(Signals == 1);
    PageIsSegment = false;
  }

  SetFS(0);
}
#endif
