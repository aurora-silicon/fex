// Stores to the page that the storing code itself is on. FEX leaves its translation after such a store, as the code may have changed. By
// then everything that earlier instructions calculated has to be in the guest state, also what the translation keeps for itself until the
// end of a block: upper halves of YMM registers, MMX registers and the x87 stack. And changes of the code still have to be seen.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef __x86_64__
#define REG "r"
#define PTR "qword ptr "
#define GET_UCONTEXT
#define UCONTEXT_SI "rdx + 112"
#define UCONTEXT_SP "rdx + 160"
#define UCONTEXT_IP "rdx + 168"
#define FORK "  mov eax, 57\n  syscall\n"
#define FORK_CLOBBERS , "r11"
#define MOV_DX_1 "  .byte 0x48, 0xBA, 1, 0, 0, 0, 0, 0, 0, 0\n"
#else
#define REG "e"
#define PTR "dword ptr "
#define GET_UCONTEXT "  mov ecx, [esp + 12]\n"
#define UCONTEXT_SI "ecx + 40"
#define UCONTEXT_SP "ecx + 48"
#define UCONTEXT_IP "ecx + 76"
#define FORK "  mov eax, 2\n  int 0x80\n"
#define FORK_CLOBBERS
#define MOV_DX_1 "  .byte 0xBA, 1, 0, 0, 0\n"
#endif

// Never called, this only holds the code that the tests copy to a page of its own.
// di = data on that page, si = input, bx = another pointer, cx = count, dx = 0 and the result.
[[gnu::used, gnu::noinline]]
static void TestCode() {
  asm(".pushsection .rodata\n"

      "CopyYMM:\n" // bx = old value of the register
      "  vmovdqu ymm0, [" REG "bx]\n"
      "  jmp 2f\n" // Ends the block
      "2:\n"
      "  vmovdqu ymm0, [" REG "si]\n"
      "  vmovdqu [" REG "di], ymm0\n"
      "  vzeroupper\n"
      "  ret\n"
      "CopyYMMEnd:\n"

      "DoubleX87:\n"
      "  fld qword ptr [" REG "si]\n"
      "  fadd st(0), st(0)\n"
      "  fstp qword ptr [" REG "di]\n"
      "  ret\n"
      "DoubleX87End:\n"

      // When it gets to the store, only the top of the x87 stack is waiting to be stored: the first fnstsw stores the rest. The fst uses
      // a register from the block before, so that FEX can't keep the stack within this block.
      // The result is the status word. bx = where to store the x87 register
      "MoveTopX87:\n"
      "  fninit\n"
      "  fld1\n"
      "  jmp 2f\n" // Ends the block
      "2:\n"
      "  fst qword ptr [" REG "bx]\n"
      "  fnstsw ax\n"
      "  fincstp\n"
      "  mov dword ptr [" REG "di], ecx\n"
      "  fnstsw ax\n"
      "  movzx edx, ax\n"
      "  fninit\n"
      "  ret\n"
      "MoveTopX87End:\n"

      "DoubleMMX:\n"
      "  movq mm0, qword ptr [" REG "si]\n"
      "  paddd mm0, mm0\n"
      "  movq qword ptr [" REG "di], mm0\n"
      "  emms\n"
      "  ret\n"
      "DoubleMMXEnd:\n"

      // Each iteration adds the input to a sum on the x87 stack and a constant to dx, and then changes the constant for the next iteration.
      // The result is 0 if the sum isn't the number behind the input. bx = something to load after the store.
      "ChangeInLoop:\n"
      "  fldz\n"
      "2:\n"
      "  .byte 0xB8, 1, 0, 0, 0\n" // mov eax, 1
      "  .skip 32, 0x90\n"         // So that it's clear that the store doesn't change what follows it
      "  add edx, eax\n"
      "  fadd qword ptr [" REG "si]\n"
      "  inc dword ptr [" REG "di]\n"
      "  add edx, dword ptr [" REG "bx]\n"
      "  dec ecx\n"
      "  jnz 2b\n"
      "  fcomp qword ptr [" REG "si + 8]\n"
      "  fnstsw ax\n"
      "  and ah, 0x45\n"
      "  cmp ah, 0x40\n" // Equal
      "  je 3f\n"
      "  xor edx, edx\n"
      "3:\n"
      "  ret\n"
      "ChangeInLoopEnd:\n"

      // Calls a function with a value in an x87 register right after the store. The function stores the register to bx.
      "StoreAndCall:\n"
      "  fld qword ptr [" REG "si]\n"
      "  mov dword ptr [" REG "di], 1\n"
      "  call 2f\n"
      "  ret\n"
      "2:\n"
      "  fstp qword ptr [" REG "bx]\n"
      "  ret\n"
      "StoreAndCallEnd:\n"

      // The same, but the return address becomes the constant of the function's first instruction, which was 1 before. The store writes
      // data behind the function, so that a lost value doesn't change the code. di = stack pointer for that
      "PushToCallee:\n"
      "  fld qword ptr [" REG "si]\n"
      "  mov " REG "cx, " REG "sp\n"
      "  mov " REG "sp, " REG "di\n"
      "  fld qword ptr [" REG "sp + 8]\n"
      "  fstp qword ptr [" REG "sp + 8]\n"
      "  call 2f\n"
      "PushToCalleeReturn:\n"
      "  mov " REG "sp, " REG "cx\n"
      "  ret\n"
      "PushToCalleeOnlyCall:\n"
      "  fld1\n"
      "  call 2f\n"
      "  ret\n"
      "  .skip 64, 0x90\n"
      "2:\n" MOV_DX_1 "PushToCalleeStack:\n"
      "  fstp qword ptr [" REG "bx]\n"
      "  ret\n"
      "  .skip 5, 0x90\n"
      "  .double 2.0\n"
      "PushToCalleeEnd:\n"

      // The next ones have a value on the x87 stack while they change code that runs right after that, although the first byte they store
      // is far away from it. The old code returns 1. `fninit` is there because the value can get lost.

      // Copies a changed version over the whole function, itself included.
      "CopyForward:\n"
      "  .skip 64, 0x90\n"
      "  fld1\n" // EntryOffset
      "  rep movsb\n"
      "  .byte 0xBA, 1, 0, 0, 0\n" // mov edx, 1
      "  fninit\n"
      "  ret\n"
      "CopyForwardEnd:\n"

      // Copies a changed version of what follows, starting at the end.
      "CopyBackward:\n"
      "  std\n"
      "  fld1\n"
      "  rep movsb\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "  cld\n"
      "  fninit\n"
      "  ret\n"
      "  .skip 64, 0x90\n"
      "CopyBackwardEnd:\n"

      // Replaces everything up to `fninit` with `rep stosd`, which does nothing once it is done, so this returns 0.
      "Fill:\n"
      "  .skip 59, 0x90\n"
      "  mov eax, 0xABF3ABF3\n" // EntryOffset - 5
      "  fld1\n"
      "  rep stosd\n"     // F3 AB, at an even address
      "  .byte 0xB2, 1\n" // mov dl, 1
      "  .byte 0x66, 0x90\n"
      "  fninit\n" // Offset 72
      "  ret\n"
      "FillEnd:\n"

      // The code after `fxsave` is where that stores xmm0.
      "SaveState:\n"
      "  .skip 151, 0x90\n"
      "  movdqu xmm0, [" REG "si]\n" // Offset 151
      "  fld1\n"
      "  fxsave [" REG "di]\n"
      "SaveStateXMM0:\n" // Offset 160
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "  fninit\n"
      "  ret\n"
      "  .skip 8, 0x90\n"
      "SaveStateEnd:\n"

      // Changes a function and calls it. FEX can put such a small one into the block of its caller.
      "ChangeCallee:\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "  ret\n"
      "  .skip 58, 0x90\n"
      "  fld1\n" // EntryOffset
      "  mov dword ptr [" REG "di], 2\n"
      "  call ChangeCallee\n"
      "  fninit\n"
      "  ret\n"
      "ChangeCalleeEnd:\n"

      // Calls a function that is more than 16 KB after the first instruction. The return address becomes the constant of the function's
      // first instruction, which was 1 before. di = stack pointer for that. FEX can put this function into the block as well, but doesn't
      // count its address as a part of it. The jump is there because the block has to reach the function's page.
      "CallFarAhead:\n"
      "  .skip 64, 0x90\n"
      "  jmp 2f\n" // EntryOffset
      "  .skip 16315, 0x90\n"
      "2:\n" // Offset 16384
      "  fld1\n"
      "  mov " REG "cx, " REG "sp\n"
      "  mov " REG "sp, " REG "di\n"
      "  call 3f\n"
      "CallFarAheadReturn:\n"
      "  mov " REG "sp, " REG "cx\n"
      "  fninit\n"
      "  ret\n"
      "  .skip 64, 0x90\n"
      "3:\n" MOV_DX_1 "CallFarAheadStack:\n"
      "  ret\n"
      "CallFarAheadEnd:\n"

      // Two functions that call a retpoline, which jumps to the address in ax. They change it right before that, so that it takes cx. FEX
      // replaces the call with one to the address in the register. One retpoline is in front of its caller, the other one behind it.
      "ChangeRetpoline:\n"
      "3:\n"
      "  call 2f\n"
      "4:\n"
      "  pause\n"
      "  lfence\n"
      "  jmp 4b\n"
      "2:\n"
      "  mov [" REG "sp], " REG "ax\n"
      "  ret\n"
      "ChangeRetpolineFrontEnd:\n"
      "  .org ChangeRetpoline + 64, 0x90\n"
      "  lea " REG "cx, [" REG "ax + 224]\n" // Offset 288
      "  add " REG "ax, 192\n"               // Offset 256
      "  fld1\n"
      "  mov byte ptr [" REG "di], 0x0C\n"
      "  call 3b\n"
      "  fninit\n"
      "  ret\n"
      "  .org ChangeRetpoline + 128, 0x90\n"
      "  lea " REG "cx, [" REG "ax + 160]\n"
      "  add " REG "ax, 128\n"
      "  fld1\n"
      "  mov byte ptr [" REG "di], 0x0C\n"
      "  call 3f\n"
      "  fninit\n"
      "  ret\n"
      "  .org ChangeRetpoline + 192, 0x90\n"
      "3:\n"
      "  call 2f\n"
      "4:\n"
      "  pause\n"
      "  lfence\n"
      "  jmp 4b\n"
      "2:\n"
      "  mov [" REG "sp], " REG "ax\n"
      "  ret\n"
      "ChangeRetpolineBehindEnd:\n"
      "  .org ChangeRetpoline + 256, 0x90\n"
      "  mov edx, 1\n"
      "  ret\n"
      "  .org ChangeRetpoline + 288, 0x90\n"
      "  mov edx, 2\n"
      "  ret\n"
      "ChangeRetpolineEnd:\n"

      // Parts of functions that store twice: one of the first three, one of the last three, and the stores between them. The first store
      // changes data, the second one changes the instruction behind it, which returned 1 before. bx = 32 bytes, si = what the second one
      // changes.
      "LoadX87:\n"
      "  fld1\n"
      "LoadX87End:\n"
      "LoadMMX:\n"
      "  movq mm0, qword ptr [" REG "bx]\n"
      "LoadMMXEnd:\n"
      "LoadYMM:\n"
      "  vmovdqu ymm0, [" REG "bx]\n"
      "LoadYMMEnd:\n"

      "StoreTwice:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  mov byte ptr [" REG "si], 2\n"
      "  .byte 0xBA, 1, 0, 0, 0\n" // mov edx, 1
      "StoreTwiceEnd:\n"

      // si = end of what the push changes, bx = the new instructions
      "StoreAndPush:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  mov " REG "ax, [" REG "bx]\n"
      "  xchg " REG "sp, " REG "si\n"
      "  push " REG "ax\n"
      "  xchg " REG "sp, " REG "si\n"
      "  .byte 0x0F, 0x1F, 0x00\n" // nop, as 64-bit code pushes 8 bytes
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "StoreAndPushEnd:\n"

      "StoreInNextBlock:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  jmp 2f\n"
      "2:\n"
      "  mov byte ptr [" REG "si], 2\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "StoreInNextBlockEnd:\n"

      // Only if cx isn't 0
      "StoreSometimes:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  test ecx, ecx\n"
      "  jz 2f\n"
      "  mov byte ptr [" REG "si], 2\n"
      "2:\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "StoreSometimesEnd:\n"

      // FEX checks for signals at the start of a loop, right behind the changed instruction.
      "StoreBeforeLoop:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  mov byte ptr [" REG "si], 2\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "2:\n"
      "  dec ecx\n"
      "  jnz 2b\n"
      "StoreBeforeLoopEnd:\n"

      // Calls a function on another page between the stores. bx + 32 = its address
      "StoreCallStore:\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  call " PTR "[" REG "bx + 32]\n"
      "  mov byte ptr [" REG "si], 2\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "StoreCallStoreEnd:\n"

      // The same, but the function begins with a signal handler that doesn't return. The load from bx fails, and that handler sends the
      // signal, which is blocked until it returns.
      "StoreSignalCallStore:\n"
      "  fld1\n"
      "  mov dword ptr [" REG "di], 7\n"
      "  add edx, dword ptr [" REG "bx]\n"
      "  call " PTR "[" REG "bx + 32]\n"
      "  mov byte ptr [" REG "si], 2\n"
      "StoreSignalCallStoreChanged:\n"
      "  .byte 0xBA, 1, 0, 0, 0\n"
      "  fninit\n"
      "  ret\n"
      "StoreSignalCallStoreEnd:\n"

      // A signal handler that goes on with the interrupted code by itself. That only needs these registers from the signal frame.
      "JumpBack:\n" GET_UCONTEXT "  mov " REG "si, [" UCONTEXT_SI "]\n"
      "  mov " REG "sp, [" UCONTEXT_SP "]\n"
      "  jmp " PTR "[" UCONTEXT_IP "]\n"
      "JumpBackEnd:\n"

      "ReleaseNone:\n"
      "  ret\n"
      "ReleaseNoneEnd:\n"
      "ReleaseX87:\n"
      "  fninit\n"
      "  ret\n"
      "ReleaseX87End:\n"
      "ReleaseMMX:\n"
      "  emms\n"
      "  ret\n"
      "ReleaseMMXEnd:\n"
      "ReleaseYMM:\n"
      "  vzeroupper\n"
      "  ret\n"
      "ReleaseYMMEnd:\n"

      // Returns the result of fork.
      "StoreAndFork:\n"
      "  fld1\n"
      "  mov dword ptr [" REG "di], 1\n" FORK "  mov edx, eax\n"
      "  fstp st(0)\n"
      "  ret\n"
      "StoreAndForkEnd:\n"

      ".popsection\n");
}

extern "C" {
extern const uint8_t CopyYMM[] __attribute__((visibility("hidden"))), CopyYMMEnd[] __attribute__((visibility("hidden")));
extern const uint8_t DoubleX87[] __attribute__((visibility("hidden"))), DoubleX87End[] __attribute__((visibility("hidden")));
extern const uint8_t MoveTopX87[] __attribute__((visibility("hidden"))), MoveTopX87End[] __attribute__((visibility("hidden")));
extern const uint8_t DoubleMMX[] __attribute__((visibility("hidden"))), DoubleMMXEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ChangeInLoop[] __attribute__((visibility("hidden"))), ChangeInLoopEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreAndCall[] __attribute__((visibility("hidden"))), StoreAndCallEnd[] __attribute__((visibility("hidden")));
extern const uint8_t PushToCallee[] __attribute__((visibility("hidden"))), PushToCalleeEnd[] __attribute__((visibility("hidden")));
extern const uint8_t PushToCalleeReturn[] __attribute__((visibility("hidden"))), PushToCalleeStack[] __attribute__((visibility("hidden")));
extern const uint8_t PushToCalleeOnlyCall[] __attribute__((visibility("hidden")));
extern const uint8_t CopyForward[] __attribute__((visibility("hidden"))), CopyForwardEnd[] __attribute__((visibility("hidden")));
extern const uint8_t CopyBackward[] __attribute__((visibility("hidden"))), CopyBackwardEnd[] __attribute__((visibility("hidden")));
extern const uint8_t Fill[] __attribute__((visibility("hidden"))), FillEnd[] __attribute__((visibility("hidden")));
extern const uint8_t SaveState[] __attribute__((visibility("hidden"))), SaveStateEnd[] __attribute__((visibility("hidden")));
extern const uint8_t SaveStateXMM0[] __attribute__((visibility("hidden")));
extern const uint8_t ChangeCallee[] __attribute__((visibility("hidden"))), ChangeCalleeEnd[] __attribute__((visibility("hidden")));
extern const uint8_t CallFarAhead[] __attribute__((visibility("hidden"))), CallFarAheadEnd[] __attribute__((visibility("hidden")));
extern const uint8_t CallFarAheadReturn[] __attribute__((visibility("hidden"))), CallFarAheadStack[] __attribute__((visibility("hidden")));
extern const uint8_t ChangeRetpoline[] __attribute__((visibility("hidden"))), ChangeRetpolineEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ChangeRetpolineFrontEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ChangeRetpolineBehindEnd[] __attribute__((visibility("hidden")));
extern const uint8_t LoadX87[] __attribute__((visibility("hidden"))), LoadX87End[] __attribute__((visibility("hidden")));
extern const uint8_t LoadMMX[] __attribute__((visibility("hidden"))), LoadMMXEnd[] __attribute__((visibility("hidden")));
extern const uint8_t LoadYMM[] __attribute__((visibility("hidden"))), LoadYMMEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreTwice[] __attribute__((visibility("hidden"))), StoreTwiceEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreAndPush[] __attribute__((visibility("hidden"))), StoreAndPushEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreInNextBlock[] __attribute__((visibility("hidden"))), StoreInNextBlockEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreSometimes[] __attribute__((visibility("hidden"))), StoreSometimesEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreBeforeLoop[] __attribute__((visibility("hidden"))), StoreBeforeLoopEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreCallStore[] __attribute__((visibility("hidden"))), StoreCallStoreEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreSignalCallStore[] __attribute__((visibility("hidden")));
extern const uint8_t StoreSignalCallStoreChanged[] __attribute__((visibility("hidden")));
extern const uint8_t StoreSignalCallStoreEnd[] __attribute__((visibility("hidden")));
extern const uint8_t JumpBack[] __attribute__((visibility("hidden"))), JumpBackEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ReleaseNone[] __attribute__((visibility("hidden"))), ReleaseNoneEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ReleaseX87[] __attribute__((visibility("hidden"))), ReleaseX87End[] __attribute__((visibility("hidden")));
extern const uint8_t ReleaseMMX[] __attribute__((visibility("hidden"))), ReleaseMMXEnd[] __attribute__((visibility("hidden")));
extern const uint8_t ReleaseYMM[] __attribute__((visibility("hidden"))), ReleaseYMMEnd[] __attribute__((visibility("hidden")));
extern const uint8_t StoreAndFork[] __attribute__((visibility("hidden"))), StoreAndForkEnd[] __attribute__((visibility("hidden")));
}

namespace {
constexpr size_t PageSize = 4096;
// Where the code stores to, far behind the code itself.
constexpr size_t DataOffset = 2048;
// Where the constant is that ChangeInLoop changes.
constexpr size_t ConstantOffset = 3;
// Where some of the functions start.
constexpr size_t EntryOffset = 64;
// After a few of these stores FEX handles a page differently, so each test uses new pages.
constexpr int Pages = 16;

struct CodePage {
  uint8_t* Page;
  size_t Size;

  CodePage(const uint8_t* Code, const uint8_t* End)
    : Size((End - Code + PageSize - 1) / PageSize * PageSize) {
    Page = static_cast<uint8_t*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Page != MAP_FAILED);
    memcpy(Page, Code, End - Code);
  }

  ~CodePage() {
    munmap(Page, Size);
  }

  uint32_t Run(const void* In, const void* Other, uint32_t Count = 0) {
    return Run(0, DataOffset, In, Other, Count);
  }

  uint32_t Run(size_t Entry, size_t DataAt, const void* In, const void* Other, uint32_t Count) {
    uint32_t Result = 0;
    auto Code = Page + Entry;
    auto Data = Page + DataAt;
    // The compiler can have values in the 128 bytes below the stack pointer.
    asm volatile("sub " REG "sp, 128\n call %[Code]\n add " REG "sp, 128\n"
                 : [Code] "+a"(Code), "+D"(Data), "+S"(In), "+c"(Count), "+b"(Other), "+d"(Result)::"cc", "memory", "xmm0", "mm0",
                   "st" FORK_CLOBBERS);
    return Result;
  }
};

struct Vector {
  uint64_t Value[4];
};

uint8_t* ProtectedPage;

void Unprotect(int, siginfo_t*, void*) {
  mprotect(ProtectedPage, PageSize, PROT_READ | PROT_WRITE);
}

void UnprotectAndRaise(int, siginfo_t*, void*) {
  mprotect(ProtectedPage, PageSize, PROT_READ | PROT_WRITE);
  raise(SIGUSR1);
}

// Not inlined, because XMM registers lose their values if a signal handler doesn't return.
[[gnu::noinline]]
uint32_t RunWithSignal(CodePage& Code, const void* In, const void* Other) {
  return Code.Run(In, Other);
}

void TestChangeInLoop(int Protection) {
  constexpr uint32_t Count = 20;
  const double In[2] = {1.5, 1.5 * Count};

  for (int i = 0; i < Pages; ++i) {
    REQUIRE(mprotect(ProtectedPage, PageSize, Protection) == 0);
    CodePage Code(ChangeInLoop, ChangeInLoopEnd);
    CHECK(Code.Run(0, ConstantOffset, In, ProtectedPage, Count) == Count * (Count + 1) / 2);
    CHECK(Code.Page[ConstantOffset] == Count + 1);
  }
}

struct CodePart {
  const uint8_t* Begin;
  const uint8_t* End;
};

// Runs the two stores without and with a value in each kind of register that a translation keeps for itself.
void TestTwoStores(CodePart Stores, uint32_t Count, uint32_t Expected, bool Push = false) {
  const struct {
    const char* Name;
    CodePart Load, Release;
  } Registers[] = {
    {"none", {ReleaseNone, ReleaseNone}, {ReleaseNone, ReleaseNoneEnd}},
    {"x87", {LoadX87, LoadX87End}, {ReleaseX87, ReleaseX87End}},
    {"MMX", {LoadMMX, LoadMMXEnd}, {ReleaseMMX, ReleaseMMXEnd}},
    {"YMM", {LoadYMM, LoadYMMEnd}, {ReleaseYMM, ReleaseYMMEnd}},
  };

  for (const auto& Register : Registers) {
    if (Register.Load.Begin == LoadYMM && !__builtin_cpu_supports("avx")) {
      continue;
    }

    std::vector<uint8_t> Function;
    for (const auto& Part : {Register.Load, Stores, Register.Release}) {
      Function.insert(Function.end(), Part.Begin, Part.End);
    }
    const uint8_t Old[] = {0xBA, 1, 0, 0, 0};
    const size_t Changed = std::search(Function.begin(), Function.end(), std::begin(Old), std::end(Old)) - Function.begin();
    REQUIRE(Changed + sizeof(Old) <= Function.size());

    // The push stores as many bytes as fit into a register.
    const size_t PushEnd = Changed + sizeof(Old);
    struct {
      uint8_t Pushed[32];
      const void* Called;
    } Other {};
    memcpy(Other.Pushed, &Function[PushEnd - sizeof(void*)], sizeof(void*));
    Other.Pushed[sizeof(void*) - 4] = 2;

    INFO(Register.Name);
    std::optional<CodePage> Called;
    for (int i = 0; i < Pages; ++i) {
      // FEX goes other ways to a function that it has to translate first than to one that it knows, so use each one twice.
      if (i % 2 == 0) {
        Called.emplace(ReleaseNone, ReleaseNoneEnd);
        Other.Called = Called->Page;
      }
      CodePage Code(Function.data(), Function.data() + Function.size());
      CHECK(Code.Run(Code.Page + (Push ? PushEnd : Changed + 1), &Other, Count) == Expected);
    }
  }
}
} // namespace

TEST_CASE("SMC: store of a YMM register next to the code") {
  if (!__builtin_cpu_supports("avx")) {
    SUCCEED("Needs AVX");
    return;
  }

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(CopyYMM, CopyYMMEnd);
    const Vector In {{1, 2, 3, 4}}, Before {{5, 6, 7, 8}};
    Code.Run(&In, &Before);

    Vector Out {};
    memcpy(&Out, Code.Page + DataOffset, sizeof(Out));
    CHECK(Out.Value[0] == 1);
    CHECK(Out.Value[1] == 2);
    CHECK(Out.Value[2] == 3);
    CHECK(Out.Value[3] == 4);
  }
}

TEST_CASE("SMC: store of an x87 register next to the code") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(DoubleX87, DoubleX87End);
    const double In = 21.0;
    Code.Run(&In, nullptr);

    double Out {};
    memcpy(&Out, Code.Page + DataOffset, sizeof(Out));
    CHECK(Out == 42.0);
  }
}

TEST_CASE("SMC: store next to the code after a move of the top of the x87 stack") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(MoveTopX87, MoveTopX87End);
    double Out {};
    const auto StatusWord = Code.Run(nullptr, &Out);
    CHECK(((StatusWord >> 11) & 7) == 0);
    CHECK(Out == 1.0);
  }
}

TEST_CASE("SMC: store of an MMX register next to the code") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(DoubleMMX, DoubleMMXEnd);
    const uint64_t In = 0x0000'0003'0000'0002;
    Code.Run(&In, nullptr);

    uint64_t Out {};
    memcpy(&Out, Code.Page + DataOffset, sizeof(Out));
    CHECK(Out == 0x0000'0006'0000'0004);
  }
}

TEST_CASE("SMC: store next to the code, then a call with a value in an x87 register") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(StoreAndCall, StoreAndCallEnd);
    const double In = 1.5;
    double Out {};
    Code.Run(&In, &Out);
    CHECK(Out == In);
  }
}

TEST_CASE("SMC: store next to the code, then a call whose return address changes the called function") {
  REQUIRE(PushToCalleeEnd - PushToCalleeStack == 16); // The rest of the function, and what `fstp` stores to

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(PushToCallee, PushToCalleeEnd);
    const double In = 1.5;
    double Out {};
    CHECK(Code.Run(PushToCalleeOnlyCall - PushToCallee, 0, nullptr, &Out, 0) == 1);
    CHECK(Out == 1.0);
    // The function returns the lower half of its return address.
    const auto Return = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Code.Page + (PushToCalleeReturn - PushToCallee)));
    CHECK(Code.Run(0, PushToCalleeStack - PushToCallee, &In, &Out, 0) == Return);
    CHECK(Out == In);
    memcpy(&Out, Code.Page + (PushToCalleeEnd - PushToCallee) - sizeof(Out), sizeof(Out));
    CHECK(Out == 2.0);
  }
}

TEST_CASE("SMC: change of the code in a loop with a value in an x87 register") {
  ProtectedPage = static_cast<uint8_t*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ProtectedPage != MAP_FAILED);
  TestChangeInLoop(PROT_READ | PROT_WRITE);
  munmap(ProtectedPage, PageSize);
}

// The same, but a signal handler runs between the store and the end of the iteration.
TEST_CASE("SMC: change of the code and a signal in a loop with a value in an x87 register") {
  ProtectedPage = static_cast<uint8_t*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ProtectedPage != MAP_FAILED);
  struct sigaction Action {}, Old {};
  Action.sa_sigaction = Unprotect;
  Action.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &Action, &Old) == 0);
  TestChangeInLoop(PROT_NONE);
  REQUIRE(sigaction(SIGSEGV, &Old, nullptr) == 0);
  munmap(ProtectedPage, PageSize);
}

TEST_CASE("SMC: rep movsb from far before the code changes the next instruction") {
  const size_t Size = CopyForwardEnd - CopyForward;
  uint8_t Changed[256];
  REQUIRE(Size <= sizeof(Changed));
  memcpy(Changed, CopyForward, Size);
  Changed[EntryOffset + 5] = 2;

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(CopyForward, CopyForwardEnd);
    CHECK(Code.Run(EntryOffset, 0, Changed, nullptr, Size) == 2);
  }
}

TEST_CASE("SMC: rep movsb from far behind the code changes the next instruction") {
  constexpr size_t Unchanged = 5;
  const size_t Size = CopyBackwardEnd - CopyBackward;
  uint8_t Changed[256];
  REQUIRE(Size <= sizeof(Changed));
  memcpy(Changed, CopyBackward, Size);
  Changed[Unchanged + 1] = 2;

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(CopyBackward, CopyBackwardEnd);
    CHECK(Code.Run(0, Size - 1, Changed + Size - 1, nullptr, Size - Unchanged) == 2);
  }
}

TEST_CASE("SMC: rep stosd from far before the code changes the next instruction") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(Fill, FillEnd);
    CHECK(Code.Run(EntryOffset - 5, 0, nullptr, nullptr, 72 / 4) == 0);
  }
}

TEST_CASE("SMC: fxsave from far before the code changes the next instruction") {
  REQUIRE(SaveStateXMM0 - SaveState == 160);
  REQUIRE(SaveStateEnd - SaveStateXMM0 == 16);
  uint8_t Changed[16];
  memcpy(Changed, SaveStateXMM0, sizeof(Changed));
  Changed[1] = 2;

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(SaveState, SaveStateEnd);
    CHECK(Code.Run(151, 0, Changed, nullptr, 0) == 2);
  }
}

TEST_CASE("SMC: store to a function in front of the code, then a call of it") {
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(ChangeCallee, ChangeCalleeEnd);
    CHECK(Code.Run(EntryOffset, 1, nullptr, nullptr, 0) == 2);
  }
}

TEST_CASE("SMC: call of a function far behind the code whose return address changes the function") {
  REQUIRE(CallFarAheadEnd - CallFarAhead > 64 + 4 * 4096);

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(CallFarAhead, CallFarAheadEnd);
    const auto Return = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Code.Page + (CallFarAheadReturn - CallFarAhead)));
    CHECK(Code.Run(EntryOffset, CallFarAheadStack - CallFarAhead, nullptr, nullptr, 0) == Return);
  }
}

TEST_CASE("SMC: store to a retpoline, then a call of it") {
  // Where `mov [sp], ax` in front of `ret` has its registers
  const size_t Front = ChangeRetpolineFrontEnd - ChangeRetpoline - 3;
  const size_t Behind = ChangeRetpolineBehindEnd - ChangeRetpoline - 3;
  REQUIRE(ChangeRetpoline[Front] == 0x04);
  REQUIRE(ChangeRetpoline[Behind] == 0x04);

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(ChangeRetpoline, ChangeRetpolineEnd);
    CHECK(Code.Run(64, Front, nullptr, nullptr, 0) == 2);
  }
  for (int i = 0; i < Pages; ++i) {
    CodePage Code(ChangeRetpoline, ChangeRetpolineEnd);
    CHECK(Code.Run(128, Behind, nullptr, nullptr, 0) == 2);
  }
}

// The first store makes the page writable, so nothing stops the second one.
TEST_CASE("SMC: store next to the code, then a change of the next instruction") {
  TestTwoStores({StoreTwice, StoreTwiceEnd}, 0, 2);
}

TEST_CASE("SMC: store next to the code, then a push that changes the next instruction") {
  TestTwoStores({StoreAndPush, StoreAndPushEnd}, 0, 2, true);
}

TEST_CASE("SMC: store next to the code, then a jump and a change of the next instruction") {
  TestTwoStores({StoreInNextBlock, StoreInNextBlockEnd}, 0, 2);
}

TEST_CASE("SMC: store next to the code, then a change of the next instruction that is sometimes skipped") {
  TestTwoStores({StoreSometimes, StoreSometimesEnd}, 0, 1);
  TestTwoStores({StoreSometimes, StoreSometimesEnd}, 1, 2);
}

TEST_CASE("SMC: store next to the code, then a change of the last instruction before a loop") {
  TestTwoStores({StoreBeforeLoop, StoreBeforeLoopEnd}, 3, 2);
}

// The function mustn't return to the old translation, which doesn't notice the second store.
TEST_CASE("SMC: store next to the code, then a call of a function on another page and a change of the next instruction") {
  TestTwoStores({StoreCallStore, StoreCallStoreEnd}, 0, 2);
}

TEST_CASE("SMC: store next to the code, then a call, a signal handler that doesn't return, and a change of the next instruction") {
  ProtectedPage = static_cast<uint8_t*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ProtectedPage != MAP_FAILED);
  CodePage Handler(JumpBack, JumpBackEnd);

  struct sigaction Action {}, OldSEGV {}, OldUSR1 {};
  Action.sa_sigaction = UnprotectAndRaise;
  Action.sa_flags = SA_SIGINFO;
  sigaddset(&Action.sa_mask, SIGUSR1);
  REQUIRE(sigaction(SIGSEGV, &Action, &OldSEGV) == 0);
  Action = {};
  memcpy(&Action.sa_sigaction, &Handler.Page, sizeof(Handler.Page));
  Action.sa_flags = SA_SIGINFO | SA_NODEFER; // As nothing restores the signal mask
  REQUIRE(sigaction(SIGUSR1, &Action, &OldUSR1) == 0);

  for (int i = 0; i < Pages; ++i) {
    CodePage Called(ReleaseNone, ReleaseNoneEnd);
    memcpy(ProtectedPage + 32, &Called.Page, sizeof(Called.Page));
    REQUIRE(mprotect(ProtectedPage, PageSize, PROT_NONE) == 0);

    CodePage Code(StoreSignalCallStore, StoreSignalCallStoreEnd);
    CHECK(RunWithSignal(Code, Code.Page + (StoreSignalCallStoreChanged - StoreSignalCallStore) + 1, ProtectedPage) == 2);
  }

  REQUIRE(sigaction(SIGUSR1, &OldUSR1, nullptr) == 0);
  REQUIRE(sigaction(SIGSEGV, &OldSEGV, nullptr) == 0);
  munmap(ProtectedPage, PageSize);
}

// The child of a fork frees what the emulator has for the other threads, with all signals blocked. That mustn't fault, whatever the
// emulator still has to do because of the store.
TEST_CASE("SMC: store next to the code, then fork in a process with another thread") {
  int Pipe[2];
  REQUIRE(pipe(Pipe) == 0);
  std::thread Waiting([&] {
    char Byte;
    [[maybe_unused]] auto Result = read(Pipe[0], &Byte, 1);
  });

  for (int i = 0; i < Pages; ++i) {
    CodePage Code(StoreAndFork, StoreAndForkEnd);
    const pid_t Child = Code.Run(nullptr, nullptr);
    if (Child == 0) {
      _exit(0);
    }
    int Status = -1;
    CHECK(waitpid(Child, &Status, 0) == Child);
    CHECK(Status == 0);
  }

  close(Pipe[1]);
  Waiting.join();
  close(Pipe[0]);
}
