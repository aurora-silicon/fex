// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

// DF in a signal frame must be the value at the fault. FEX stored it at the end of the block, so after STD, a new block and CLD the handler
// still saw it set. If the handler then moved RIP, FEX went on with the state from the frame, and string instructions ran backwards.

#ifndef REG_RIP
#define REG_RIP REG_EIP
#endif

static char* ProtectedPage;
static size_t PageSize;
static unsigned long HandlerDF;
static bool Skip;

// Size of "mov byte ptr [rax], 1"
constexpr int FaultingInstructionSize = 3;

static void Handler(int, siginfo_t*, void* Context) {
  auto& gregs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  HandlerDF = gregs[REG_EFL] & 0x400;
  if (Skip) {
    gregs[REG_RIP] += FaultingInstructionSize;
  } else {
    mprotect(ProtectedPage, PageSize, PROT_READ | PROT_WRITE);
  }
}

static void Run(bool SkipInstruction) {
  Skip = SkipInstruction;
  PageSize = sysconf(_SC_PAGESIZE);
  ProtectedPage = static_cast<char*>(mmap(nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ProtectedPage != MAP_FAILED);

  char Source[] = "0123456789abcdef";
  char Dest[17] = "................";
  void* Src = Source + 8;
  void* Dst = Dest + 8;
  void* Page = ProtectedPage;
  HandlerDF = ~0UL;

  // The jump ends the block in which STD is, so that the context has DF set before the CLD
  __asm volatile("std;"
                 "jmp 1f;"
                 "1:"
                 "cld;"
                 "mov byte ptr [%[Page]], 1;"
                 "movsb;"
                 "movsb;"
                 "cld;"
                 : [Src] "+S"(Src), "+D"(Dst)
                 : [Page] "a"(Page)
                 : "cc", "memory");

  CHECK(HandlerDF == 0);
  CHECK(Src == Source + 10);
  CHECK(Dst == Dest + 10);
  CHECK(strcmp(Dest, "........89......") == 0);
  munmap(ProtectedPage, PageSize);
}

TEST_CASE("Signals: DF at a fault") {
  struct sigaction act {};
  act.sa_sigaction = Handler;
  act.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &act, nullptr) == 0);

  Run(false);
  Run(true);
}
