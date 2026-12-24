// SPDX-License-Identifier: MIT
// A thread that waits keeps its code buffer until it needs code again. The memory of these buffers must not add up, but a buffer must keep
// its memory as long as any thread can still get into it. See ContextImpl::GiveBackOldCodeBuffers.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <algorithm>
#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using FEXCore::Core::CPUState;

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {};
  }
};

// Runs in place of the barrier, with the number of the call. The first one only finds out if there is a barrier. The second one comes after
// the threads are marked, and the third one after their caches are clear.
std::function<bool(int)> OnBarrier;
int Barriers;

struct Env {
  static constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  static constexpr size_t BufferSize = 16 * 1024 * 1024;
  static constexpr uint8_t Written = 0xAA;

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  std::vector<FEXCore::Core::InternalThreadState*> Threads;

  // With an L2 cache, L1 can have entries that nothing else knows.
  explicit Env(size_t NumThreads, bool L2Cache = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, "16777216");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MAXCODEBUFFERSIZE, "16777216");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, L2Cache ? "0" : "1");

    CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    for (size_t i = 0; i < NumThreads; ++i) {
      AddThread();
    }
  }

  ~Env() {
    for (auto* Thread : Threads) {
      const auto Stack = Thread->CallRetStackBase;
      CTX->DestroyThread(Thread);
      munmap(Stack, StackSize);
    }
    CTX.reset();
    OnBarrier = {};
    FEXCore::Config::Shutdown();
  }

  FEXCore::Core::InternalThreadState* AddThread() {
    auto Thread = CTX->CreateThread();
    auto Stack = mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Stack != MAP_FAILED);
    Thread->CallRetStackBase = Stack;
    Thread->CurrentFrame->State.callret_sp = reinterpret_cast<uint64_t>(Stack) + StackSize / 4;
    Threads.push_back(Thread);
    return Thread;
  }

  FEXCore::Context::ContextImpl* Impl() {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  // Fills the newest buffer and returns where it is. This doesn't keep a reference, as that would count.
  uint8_t* Fill() {
    auto Base = Impl()->GetLatest()->GetBufferBase();
    memset(Base, Written, BufferSize);
    return Base;
  }

  // What happens when a buffer is full
  void Replace() {
    (void)Impl()->StartLargerCodeBuffer(Impl()->GetLatest());
    Impl()->RetireOldCodeBuffers();
    Impl()->GiveBackOldCodeBuffers();
  }

  // Makes the thread go to the newest buffer, as if it had compiled something.
  void Compile(FEXCore::Core::InternalThreadState* Thread) {
    std::shared_lock lk(CTX->GetCodeInvalidationMutex());
    Thread->CPUBackend->LeaveRetiredCodeBuffer();
  }

  static auto& L1SetOf(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) {
    using L1Set = FEXCore::LookupCache::L1Set;
    const auto Mask = Thread->LookupCache->GetScaledL1PointerMask() / sizeof(L1Set);
    return reinterpret_cast<L1Set*>(Thread->LookupCache->GetL1Pointer())[FEXCore::LookupCache::HashL1Index(Address) & Mask];
  }

  // Calls OnBarrier instead of the real one from now on.
  void ReplaceBarrier(std::function<bool(int)> Function) {
    Barriers = 0;
    OnBarrier = std::move(Function);
    Impl()->ProcessBarrier = [] {
      return OnBarrier(++Barriers);
    };
  }
};

// How much of a buffer is in memory. 0 if it was freed.
size_t ResidentSize(uint8_t* Base) {
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  std::vector<unsigned char> Pages(Env::BufferSize / PageSize);
  if (mincore(Base, Env::BufferSize, Pages.data()) != 0) {
    return 0;
  }
  return std::count_if(Pages.begin(), Pages.end(), [](auto Page) { return Page & 1; }) * PageSize;
}

bool IsMapped(uint8_t* Base) {
  unsigned char Page;
  return mincore(Base, 1, &Page) == 0;
}
} // namespace

TEST_CASE("OldCodeBuffers - the memory doesn't add up while threads wait") {
  constexpr size_t NumBuffers = 24, WaitingPerBuffer = 12;
  const bool L2Cache = GENERATE(false, true);
  CAPTURE(L2Cache);
  // The first thread fills the buffers.
  Env E {1, L2Cache};
  struct Buffer {
    uint8_t* Base;
    // Doesn't count as a reference
    std::weak_ptr<FEXCore::CPU::CodeBuffer> Object;
  };
  std::vector<Buffer> Buffers;

  for (size_t i = 0; i < NumBuffers; ++i) {
    // These start to wait here and never run again. New threads have CALLRET_OUTSIDE, like threads in a system call.
    for (size_t j = 0; j < WaitingPerBuffer; ++j) {
      E.AddThread();
    }
    const auto Base = E.Fill();
    Buffers.push_back({Base, E.Impl()->GetLatest()});
    E.Replace();
    E.Compile(E.Threads[0]);

    size_t InMemory = 0;
    for (const auto& It : Buffers) {
      InMemory += ResidentSize(It.Base);
    }
    CAPTURE(i, InMemory);
    // The last one keeps its memory, as its blocks are still copied from there. The newest one isn't in the list yet.
    REQUIRE(InMemory <= Env::BufferSize);
  }

  // Nothing else can have got the addresses.
  for (const auto& It : Buffers) {
    CHECK(!It.Object.expired());
    CHECK(IsMapped(It.Base));
  }
  // When the threads run again, the rest goes as well.
  for (auto* Thread : E.Threads) {
    E.Compile(Thread);
  }
  for (size_t i = 0; i + 1 < NumBuffers; ++i) {
    CHECK(Buffers[i].Object.expired());
  }
}

TEST_CASE("OldCodeBuffers - a buffer keeps its memory while something can need it") {
  Env E {3};
  auto Thread = E.Threads[1];
  auto Frame = Thread->CurrentFrame;
  auto& Use = Frame->State.callret_use;
  const auto Base = E.Fill();
  fextl::shared_ptr<FEXCore::CPU::CodeBuffer> Reference;
  bool Locked {};

  SECTION("a thread is in translated code") {
    Use = reinterpret_cast<uint64_t>(Frame);
  }
  SECTION("a thread is in C++ code that returns to a block") {
    Use = GENERATE(CPUState::CALLRET_LEFT, CPUState::CALLRET_EMPTY, CPUState::CALLRET_IN_USE);
  }
  SECTION("a signal handler waits, and the interrupted code goes on after it") {
    Frame->SignalHandlerRefCounter = 1;
  }
  SECTION("something else has a reference") {
    Reference = E.Impl()->GetLatest();
  }
  SECTION("the memory of the call-return stack is locked") {
    if (mlock(Thread->CallRetStackBase, 4096) != 0) {
      SKIP("Can't lock memory");
    }
    Locked = true;
  }

  const auto Stack = static_cast<uint64_t*>(Thread->CallRetStackBase);
  const bool WasMarked = Use & CPUState::CALLRET_EMPTY;
  for (int i = 0; i < 3; ++i) {
    if (Locked) {
      // Before Linux 5.18, clearing it takes its lock away.
      REQUIRE(mlock(Thread->CallRetStackBase, 4096) == 0);
    }
    Stack[8] = WasMarked ? 0 : 0x10010;
    E.Replace();
    E.Compile(E.Threads[0]);
    REQUIRE(ResidentSize(Base) == Env::BufferSize);
    REQUIRE(std::all_of(Base, Base + Env::BufferSize, [](auto Byte) { return Byte == Env::Written; }));
    // A thread that drops code trusts the mark, so there must be nothing left if it got one.
    REQUIRE((!(Use & CPUState::CALLRET_EMPTY) || Stack[8] == 0));
  }

  const auto Address = reinterpret_cast<uintptr_t>(Base) + 0x1000;
  CHECK(E.CTX->IsAddressInCodeBuffer(Thread, Address));
  CHECK(!E.CTX->IsAddressInGivenBackCodeBuffer(Thread, Address));

  // The next time, nothing needs it any more.
  Use = CPUState::CALLRET_OUTSIDE;
  Frame->SignalHandlerRefCounter = 0;
  Reference.reset();
  munlock(Thread->CallRetStackBase, 4096);
  E.Replace();
  CHECK(IsMapped(Base));
  CHECK(ResidentSize(Base) == 0);
  CHECK(E.CTX->IsAddressInCodeBuffer(Thread, Address));
  CHECK(E.CTX->IsAddressInGivenBackCodeBuffer(Thread, Address));
}

TEST_CASE("OldCodeBuffers - a thread that comes back at any point finds nothing or keeps the memory") {
  Env E {2};
  auto Thread = E.Threads[1];
  auto Frame = Thread->CurrentFrame;
  auto& Use = Frame->State.callret_use;
  const auto Base = E.Fill();
  E.Replace();
  E.Compile(E.Threads[0]);
  REQUIRE(ResidentSize(Base) == Env::BufferSize);

  // The thread has nested callbacks: it has called native code, that has called translated code, and so on. The entries of the outer calls
  // are deeper in the stack. Entries that were popped are still there, too.
  constexpr uint64_t Address = 0x10010;
  const auto HostCode = reinterpret_cast<uintptr_t>(Base) + 0x1000;
  const auto Stack = static_cast<uint64_t*>(Thread->CallRetStackBase);
  constexpr size_t Entries = Env::StackSize / sizeof(uint64_t);
  const std::vector<size_t> Used {0, Entries / 4 - 2, Entries / 4 + 2, Entries / 4 + 4096, Entries - 2};
  const auto AddEntries = [&] {
    for (auto Index : Used) {
      Stack[Index] = Address;
      Stack[Index + 1] = HostCode;
    }
    for (auto& Way : Env::L1SetOf(Thread, Address).Ways) {
      Way = {.HostCode = HostCode, .GuestCode = Address};
    }
  };
  const auto StackIsEmpty = [&] {
    return std::all_of(Used.begin(), Used.end(), [&](auto Index) { return Stack[Index] == 0 && Stack[Index + 1] == 0; });
  };
  const auto FindsNothing = [&] {
    const auto& Set = Env::L1SetOf(Thread, Address);
    return Set.Ways[0].GuestCode != Address && Set.Ways[1].GuestCode != Address && StackIsEmpty();
  };
  constexpr auto Marked = CPUState::CALLRET_OUTSIDE | CPUState::CALLRET_EMPTY;
  const auto InTranslatedCode = reinterpret_cast<uint64_t>(Frame);

  SECTION("it stays outside") {
    // Dropping other code can have marked it before.
    const uint64_t Before = GENERATE(CPUState::CALLRET_OUTSIDE, CPUState::CALLRET_OUTSIDE | CPUState::CALLRET_EMPTY);
    Use = Before;
    std::vector<uint64_t> Uses;
    std::vector<bool> Nothing;
    size_t InMemory {};
    E.ReplaceBarrier([&](int Call) {
      Uses.push_back(Use);
      if (Call == 2) {
        // What the thread wrote before it left can arrive as late as here.
        AddEntries();
      }
      Nothing.push_back(FindsNothing());
      InMemory = ResidentSize(Base);
      return true;
    });
    E.Replace();

    CHECK(Uses == std::vector<uint64_t> {Before, Marked, Marked});
    CHECK(Nothing == std::vector<bool> {true, false, true});
    CHECK(InMemory == Env::BufferSize);
    CHECK(ResidentSize(Base) == 0);
    CHECK(IsMapped(Base));
  }

  const auto KeepsMemory = [&](std::function<bool(int)> Barrier, int ExpectedCalls) {
    AddEntries();
    E.ReplaceBarrier(std::move(Barrier));
    E.Replace();
    CHECK(Barriers == ExpectedCalls);
    CHECK(ResidentSize(Base) == Env::BufferSize);
    // A thread that drops code trusts the mark.
    CHECK((Use != Marked || StackIsEmpty()));

    // It doesn't stay that way.
    Use = CPUState::CALLRET_OUTSIDE;
    E.ReplaceBarrier([](int) { return true; });
    E.Replace();
    CHECK(ResidentSize(Base) == 0);
  };

  SECTION("it comes back before its caches are clear") {
    KeepsMemory(
      [&](int Call) {
        if (Call == 2) {
          Use = InTranslatedCode;
        }
        return true;
      },
      3);
  }
  SECTION("it comes back after that") {
    KeepsMemory(
      [&](int Call) {
        if (Call == 3) {
          Use = InTranslatedCode;
        }
        return true;
      },
      3);
  }
  SECTION("it comes back and leaves again") {
    const int When = GENERATE(2, 3);
    KeepsMemory(
      [&, When](int Call) {
        if (Call == When) {
          Use = CPUState::CALLRET_OUTSIDE;
        }
        return true;
      },
      3);
  }
  SECTION("it was in a signal handler, and that returns") {
    Frame->SignalHandlerRefCounter = 1;
    KeepsMemory(
      [&](int Call) {
        if (Call == 2) {
          Use = CPUState::CALLRET_IN_USE;
          Frame->SignalHandlerRefCounter = 0;
        }
        return true;
      },
      3);
  }
  SECTION("it is in a signal handler") {
    Frame->SignalHandlerRefCounter = 1;
    KeepsMemory(
      [&](int Call) {
        if (Call == 3) {
          // Too late for this time
          Frame->SignalHandlerRefCounter = 0;
        }
        return true;
      },
      3);
  }
  SECTION("the system has no such barrier") {
    const int Fails = GENERATE(1, 2, 3);
    KeepsMemory([Fails](int Call) { return Call != Fails; }, Fails);
  }
}

TEST_CASE("OldCodeBuffers - a thread with locked memory keeps no entry when it clears its caches") {
  // mlockall also locks FEX's memory. This thread moves on by itself, so nothing looks at its L1 when its old buffer is given back.
  Env E {2, false};
  auto Thread = E.Threads[1];
  const auto AddBlock = [&](uint64_t Address) {
    std::shared_lock lk(E.CTX->GetCodeInvalidationMutex());
    const std::array Pages {Address};
    const auto HostCode = reinterpret_cast<uintptr_t>(E.Impl()->GetLatest()->GetBufferBase()) + 0x1000;
    Thread->LookupCache->CacheBlockMappingNoLock(Address, Pages, HostCode, true);
  };
  constexpr uint64_t Before = 0x10010, After = 0x20020;
  AddBlock(Before);
  auto& Way = Env::L1SetOf(Thread, Before).Ways[0];
  REQUIRE(Way.GuestCode == Before);
  if (mlock(&Way, 1) != 0) {
    SKIP("Can't lock memory");
  }

  // The thread has filled the buffer.
  {
    std::shared_lock lk(E.CTX->GetCodeInvalidationMutex());
    E.CTX->ClearCodeCache(Thread);
  }
  REQUIRE(Way.GuestCode == 0);

  // Another thread replaces the next one. Builds with assertions check the whole table then.
  AddBlock(After);
  E.Replace();
  CHECK(Env::L1SetOf(Thread, After).Ways[0].GuestCode == 0);
}

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
// Without an L2 cache, nothing looks for entries that are left in L1, as there are none. This is about the check that finds a new way to
// add some.
TEST_CASE("OldCodeBuffers - an entry that is left in L1 is found") {
  Env E {2, false};
  auto Thread = E.Threads[1];
  const auto HostCode = reinterpret_cast<uintptr_t>(E.Impl()->GetLatest()->GetBufferBase()) + 0x1000;
  constexpr uint64_t Listed = 0x10010, NotListed = 0x20020;
  {
    std::shared_lock lk(E.CTX->GetCodeInvalidationMutex());
    const std::array Pages {Listed};
    Thread->LookupCache->CacheBlockMappingNoLock(Listed, Pages, HostCode, true);
  }
  E.ReplaceBarrier([](int) { return true; });

  constexpr std::array AssertionSignals {SIGILL, SIGTRAP, SIGABRT};
  enum class Add { Nothing, BeforeRetiring, AfterRetiring };
  const auto EndsWithAssertion = [&](Add When) {
    const auto Child = fork();
    REQUIRE(Child != -1);
    if (Child == 0) {
      // No core dump, and nothing from Catch
      prctl(PR_SET_DUMPABLE, 0);
      for (auto Signal : AssertionSignals) {
        signal(Signal, SIG_DFL);
      }
      const auto AddEntry = [&] {
        Env::L1SetOf(Thread, NotListed).Ways[0] = {.HostCode = HostCode, .GuestCode = NotListed};
      };
      if (When == Add::BeforeRetiring) {
        AddEntry();
      }
      (void)E.Impl()->StartLargerCodeBuffer(E.Impl()->GetLatest());
      E.Impl()->RetireOldCodeBuffers();
      // The last buffer is kept for its blocks, so it takes another one.
      E.Compile(E.Threads[0]);
      (void)E.Impl()->StartLargerCodeBuffer(E.Impl()->GetLatest());
      E.Impl()->RetireOldCodeBuffers();
      if (When == Add::AfterRetiring) {
        AddEntry();
      }
      E.Impl()->GiveBackOldCodeBuffers();
      _exit(Barriers == 3 ? 0 : 1);
    }
    int Status {};
    REQUIRE(waitpid(Child, &Status, 0) == Child);
    const bool Assertion = WIFSIGNALED(Status) && std::ranges::count(AssertionSignals, WTERMSIG(Status)) != 0;
    REQUIRE((Assertion || (WIFEXITED(Status) && WEXITSTATUS(Status) == 0)));
    return Assertion;
  };
  CHECK(!EndsWithAssertion(Add::Nothing));
  CHECK(EndsWithAssertion(Add::BeforeRetiring));
  CHECK(EndsWithAssertion(Add::AfterRetiring));
}
#endif
