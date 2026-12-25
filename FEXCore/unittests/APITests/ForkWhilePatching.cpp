// SPDX-License-Identifier: MIT
// A thread that patches an unaligned access holds the lock of its block. If another thread forks at that moment, the child has the locked
// block, but not the thread that would unlock it.
#include <catch2/catch_test_macros.hpp>

// Only the ARM64 JIT patches its code.
#ifdef ARCHITECTURE_arm64
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SpinWaitLock.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
using Header = FEXCore::CPU::CPUBackend::JITCodeHeader;
using Tail = FEXCore::CPU::CPUBackend::JITCodeTail;

// The barrier's place and `stlr w0, [x1]`. For an unaligned address they become `dmb ish` and `str w0, [x1, xzr]`, in this order.
constexpr std::array<uint32_t, 2> Code {0xD503201F, 0x889FFC20};
constexpr std::array<uint32_t, 2> HalfPatchedCode {0xD5033BBF, 0x889FFC20};
constexpr std::array<uint32_t, 2> PatchedCode {0xD5033BBF, 0xB83F6820};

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

// A thread that writes to a protected page stops there until it may go on. Then the page is writable again.
struct WriteTrap {
  static inline void* Page;
  static inline size_t PageSize;
  static inline std::atomic<bool> Stopped;
  static inline std::atomic<bool> GoOn;
  struct sigaction OldAction {};

  explicit WriteTrap(void* TrapPage) {
    Page = TrapPage;
    PageSize = ::sysconf(_SC_PAGESIZE);
    Stopped = false;
    GoOn = false;

    struct sigaction Action {};
    Action.sa_sigaction = [](int, siginfo_t* Info, void*) {
      if (Info->si_addr != Page) {
        // Something else is wrong. It happens again right away, and then ends the process.
        ::signal(SIGSEGV, SIG_DFL);
        return;
      }
      Stopped = true;
      while (!GoOn) {
        ::usleep(1000);
      }
      Open();
    };
    Action.sa_flags = SA_SIGINFO;
    REQUIRE(::sigaction(SIGSEGV, &Action, &OldAction) == 0);
    REQUIRE(::mprotect(Page, PageSize, PROT_READ | PROT_EXEC) == 0);
  }

  ~WriteTrap() {
    ::sigaction(SIGSEGV, &OldAction, nullptr);
  }

  static void Open() {
    ::mprotect(Page, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC);
  }

  static bool WaitUntilStopped() {
    const auto End = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!Stopped && std::chrono::steady_clock::now() < End) {
      ::usleep(1000);
    }
    return Stopped;
  }
};

struct ForkEnv {
  static constexpr size_t CallRetStackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;

  ForkEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");

    CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
  }

  ~ForkEnv() {
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Core::InternalThreadState* CreateThread() {
    auto Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    auto Ptr = ::mmap(nullptr, CallRetStackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    Thread->CallRetStackBase = Ptr;
    return Thread;
  }

  void DestroyThread(FEXCore::Core::InternalThreadState* Thread) {
    const auto CallRetStack = Thread->CallRetStackBase;
    CTX->DestroyThread(Thread);
    ::munmap(CallRetStack, CallRetStackSize);
  }

  // As the frontend does it for a guest's fork
  pid_t Fork(FEXCore::Core::InternalThreadState* Thread) {
    CTX->PauseBeforeFork();
    CTX->LockBeforeFork(Thread);
    const pid_t Pid = ::fork();
    if (Pid == 0) {
      // If the child hangs, this ends it.
      ::alarm(10);
    }
    CTX->UnlockAfterFork(Thread, Pid == 0);
    CTX->ResumeAfterFork(Pid == 0);
    return Pid;
  }
};

// A block with its access at the start of a page. The barrier's place is at the end of the page before, and the tail two pages after.
// Nothing can access the page in between. Code caches can have such pages as well, until they are loaded.
struct Block {
  uint32_t* Access;
  Tail* BlockTail;
  size_t PageSize = ::sysconf(_SC_PAGESIZE);

  explicit Block(FEXCore::CPU::CodeBuffer& Buffer) {
    const auto Ptr = Buffer.AtomicAllocateBuffer(PageSize * 4).BufferAllocationOffset;
    REQUIRE(Ptr != nullptr);
    const auto Begin = reinterpret_cast<uintptr_t>(Ptr);
    const auto AccessBegin = FEXCore::AlignUp(Begin + sizeof(Header) + sizeof(uint32_t), PageSize);
    const auto TailBegin = AccessBegin + 2 * PageSize;

    new (Ptr) Header {.OffsetToBlockTail = static_cast<uint32_t>(TailBegin - Begin)};
    Access = reinterpret_cast<uint32_t*>(AccessBegin);
    Access[-1] = Code[0];
    Access[0] = Code[1];
    BlockTail = new (reinterpret_cast<void*>(TailBegin)) Tail {};
    BlockTail->Size = TailBegin + sizeof(Tail) - Begin;
    BlockTail->RIP = 0x10000;
    BlockTail->GuestSize = 1;
    Buffer.MarkBlockStart(Ptr);
    REQUIRE(::mprotect(reinterpret_cast<void*>(AccessBegin + PageSize), PageSize, PROT_NONE) == 0);
  }

  ~Block() {
    // The buffer is used again.
    ::mprotect(reinterpret_cast<char*>(Access) + PageSize, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC);
  }
  Block(const Block&) = delete;
  Block& operator=(const Block&) = delete;

  std::array<uint32_t, 2> GetCode() const {
    return {Access[-1], Access[0]};
  }

  bool IsLocked() const {
    return std::atomic_ref<uint32_t>(BlockTail->SpinLockFutex).load() != 0;
  }

  // As the signal handler does it for an unaligned address. Returns whether the thread can go on with the barrier.
  bool Patch(FEXCore::Core::InternalThreadState* Thread) const {
    std::array<uint64_t, 32> GPRs {};
    FEXCore::ArchHelpers::Arm64::EmulatedAtomicState AtomicState;
    return FEXCore::ArchHelpers::Arm64::HandleUnalignedAccess(Thread, FEXCore::ArchHelpers::Arm64::UnalignedHandlerType::HalfBarrier,
                                                              reinterpret_cast<uintptr_t>(Access), GPRs.data(), AtomicState) == -4;
  }
};
} // namespace

TEST_CASE("ForkWhilePatching - the child can patch the same block") {
  ForkEnv Env;
  auto Forking = Env.CreateThread();
  auto Patching = Env.CreateThread();
  const Block Shared {*static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get())->GetLatest()};
  WriteTrap Trap {Shared.Access};

  // This one stops after it has written the barrier, with the lock.
  bool PatchedByThread = false;
  std::thread Patcher([&] { PatchedByThread = Shared.Patch(Patching); });
  const bool Stopped = Trap.WaitUntilStopped();
  const bool Locked = Shared.IsLocked();
  const auto CodeAtFork = Shared.GetCode();

  const pid_t Pid = Env.Fork(Forking);
  if (Pid == 0) {
    Trap.Open();
    const bool PatchedByChild = Shared.Patch(Forking);
    ::_exit(PatchedByChild && Shared.GetCode() == PatchedCode && !Shared.IsLocked() ? 0 : 1);
  }

  Trap.GoOn = true;
  Patcher.join();
  int Status {};
  while (Pid > 0 && ::waitpid(Pid, &Status, 0) == -1 && errno == EINTR) { }

  // Was the fork really in the middle of the patch?
  CHECK(Stopped);
  CHECK(Locked);
  CHECK(CodeAtFork == HalfPatchedCode);

  REQUIRE(Pid > 0);
  // 14 is SIGALRM: the child waited for the lock. 11 is SIGSEGV: it accessed the page in between.
  CHECK((WIFSIGNALED(Status) ? WTERMSIG(Status) : 0) == 0);
  CHECK((WIFEXITED(Status) ? WEXITSTATUS(Status) : -1) == 0);

  // The fork changes nothing for the parent.
  CHECK(PatchedByThread);
  CHECK(Shared.GetCode() == PatchedCode);
  CHECK(!Shared.IsLocked());

  Env.DestroyThread(Patching);
  Env.DestroyThread(Forking);
}
#else
// Without a test case here, the program has nothing to list, and ctest then runs no test at all.
TEST_CASE("ForkWhilePatching - the child can patch the same block") {
  SKIP("Needs an Arm64 host");
}
#endif
