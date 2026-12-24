#include <catch2/catch_test_macros.hpp>

#include <csetjmp>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

// A call, jump or return to address 0 has to fault there, with the registers that the code before it left.

#ifdef __x86_64__
#define REG_IP REG_RIP
#define REG_SP REG_RSP
#define REG_DI REG_RDI
#define AX "rax"
#define SI "rsi"
#define SP "rsp"
#else
#define REG_IP REG_EIP
#define REG_SP REG_ESP
#define REG_DI REG_EDI
#define AX "eax"
#define SI "esi"
#define SP "esp"
#endif

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

static constexpr uint32_t Marker = 0x1234567;
static constexpr greg_t CF = 1;

static sigjmp_buf Environment;
static volatile bool ReturnToCaller;
static volatile int Faults;
static volatile uintptr_t FaultIP, FaultSP, FaultAddress;
static volatile uint32_t FaultDI, FaultCarry, FaultTrap, FaultError;
static volatile int FaultCode;
static uintptr_t StackPointer;

static void Handler(int, siginfo_t* Info, void* Context) {
  greg_t* Registers = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  ++Faults;
  FaultIP = Registers[REG_IP];
  FaultSP = Registers[REG_SP];
  FaultDI = Registers[REG_DI];
  FaultCarry = Registers[REG_EFL] & CF;
  FaultTrap = Registers[REG_TRAPNO];
  FaultError = Registers[REG_ERR];
  FaultCode = Info->si_code;
  FaultAddress = reinterpret_cast<uintptr_t>(Info->si_addr);
  if (!ReturnToCaller) {
    siglongjmp(Environment, 1);
  }
  Registers[REG_IP] = *reinterpret_cast<uintptr_t*>(Registers[REG_SP]);
  Registers[REG_SP] += sizeof(uintptr_t);
}

static void InstallHandler() {
  struct sigaction act {};
  act.sa_sigaction = Handler;
  act.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &act, nullptr) == 0);
}

// Code has to go to the address in EAX or RAX, which is 0.
#define CHECK_NULL(Code, PushedBytes)                                                                                 \
  do {                                                                                                                \
    INFO(Code);                                                                                                       \
    Faults = 0;                                                                                                       \
    ReturnToCaller = false;                                                                                           \
    if (sigsetjmp(Environment, 1) == 0) {                                                                             \
      uintptr_t* Stack = &StackPointer;                                                                               \
      uint32_t Value = Marker;                                                                                        \
      __asm volatile("mov [" SI "], " SP "; xor eax, eax; stc;" Code : "+S"(Stack), "+D"(Value)::AX, "cc", "memory"); \
    }                                                                                                                 \
    CHECK(Faults == 1);                                                                                               \
    CHECK(FaultIP == 0);                                                                                              \
    CHECK(FaultSP == StackPointer - (PushedBytes));                                                                   \
    CHECK(FaultDI == Marker);                                                                                         \
    CHECK(FaultCarry == 1);                                                                                           \
    CHECK(FaultAddress == 0);                                                                                         \
    CHECK(FaultCode == SEGV_MAPERR);                                                                                  \
    CHECK(FaultTrap == 14);                                                                                           \
    CHECK(FaultError == 0x14);                                                                                        \
  } while (0)

// Calls Address, and gives what it returns in EAX.
__attribute__((noinline)) static uint32_t Call(uintptr_t Address) {
  uint32_t Value = Marker;
  __asm volatile("call " AX : "+a"(Address), "+D"(Value)::"ecx", "edx", "cc", "memory");
  CHECK(Value == Marker);
  return Address;
}

TEST_CASE("Signals: call, jump and return to address 0") {
  InstallHandler();

  for (int i = 0; i < 3; ++i) {
    CHECK_NULL("call " AX ";", sizeof(uintptr_t));
    CHECK_NULL("jmp " AX ";", 0);
    CHECK_NULL("push " AX "; ret;", 0);
  }

  // The handler can go on behind the call.
  Faults = 0;
  ReturnToCaller = true;
  for (int i = 0; i < 3; ++i) {
    CHECK(Call(0) == 0);
    CHECK(FaultIP == 0);
  }
  CHECK(Faults == 3);
}

TEST_CASE("Signals: a call to address 0 doesn't run code that is gone") {
  InstallHandler();

  // These addresses and 0 belong in the same slot of FEX's lookup cache.
  constexpr size_t Size = 4096;
  void* Code = MAP_FAILED;
  for (uintptr_t Address = 0x3000'0000; Address < 0x5000'0000 && Code == MAP_FAILED; Address += 0x100'0000) {
    void* Result = mmap(reinterpret_cast<void*>(Address), Size, PROT_READ | PROT_WRITE | PROT_EXEC,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (Result == reinterpret_cast<void*>(Address)) {
      Code = Result;
    } else if (Result != MAP_FAILED) {
      munmap(Result, Size);
    }
  }
  REQUIRE(Code != MAP_FAILED);

  // mov eax, 42; ret
  const uint8_t Function[] = {0xb8, 42, 0, 0, 0, 0xc3};
  memcpy(Code, Function, sizeof(Function));
  for (int i = 0; i < 3; ++i) {
    CHECK(Call(reinterpret_cast<uintptr_t>(Code)) == 42);
  }
  REQUIRE(munmap(Code, Size) == 0);

  Faults = 0;
  ReturnToCaller = true;
  CHECK(Call(0) == 0);
  CHECK(Faults == 1);
  CHECK(FaultIP == 0);
}

TEST_CASE("Signals: call to memory without code") {
  InstallHandler();
  ReturnToCaller = true;

  constexpr size_t Size = 4096;
  void* Memory = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Memory != MAP_FAILED);

  const auto Check = [](const void* Pointer, int Code) {
    const auto Address = reinterpret_cast<uintptr_t>(Pointer);
    for (int i = 0; i < 2; ++i) {
      Faults = 0;
      CHECK(Call(Address) == static_cast<uint32_t>(Address));
      CHECK(Faults == 1);
      CHECK(FaultIP == Address);
      CHECK(FaultAddress == Address);
      CHECK(FaultCode == Code);
      CHECK(FaultTrap == 14);
    }
  };

  static uint8_t Data[16] = {0xc3};
  uint8_t Stack[16] = {0xc3};
  uint8_t* Heap = static_cast<uint8_t*>(sbrk(Size));
  REQUIRE(Heap != reinterpret_cast<uint8_t*>(-1));
  *static_cast<volatile uint8_t*>(Memory) = *static_cast<volatile uint8_t*>(Heap) = 0xc3;

  Check(Memory, SEGV_ACCERR);
  Check(Data, SEGV_ACCERR);
  Check(Stack, SEGV_ACCERR);
  Check(Heap, SEGV_ACCERR);

  REQUIRE(munmap(Memory, Size) == 0);
  Check(Memory, SEGV_MAPERR);
  CHECK(FaultError == 0x14);
}
