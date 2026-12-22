// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <linux/audit.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;

  explicit TestEnv(bool Is64Bit = true, bool DisableIOUring = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEIOURING, DisableIOUring ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(Is64Bit);
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
  }

  ~TestEnv() {
    SignalDelegation.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

uint64_t DummySyscall(FEXCore::Core::CpuStateFrame*) {
  return 0;
}
} // namespace

TEST_CASE("DirectSyscallPassthroughTable") {
  TestEnv Env(true, false);

  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto Table = X64Handler->GetX64DirectPassthroughTable();
  REQUIRE(Table.size() == FEX::HLE::x64::SYSCALL_x64_MAX);
  REQUIRE(Table.size() == 512);
  REQUIRE(Table.size_bytes() == 1024);

#if defined(ARCHITECTURE_arm64) && !defined(DEBUG_STRACE)
  const auto PublicTable = BaseHandler->GetDirectPassthroughTable();
  REQUIRE(PublicTable.data() == Table.data());
  REQUIRE(PublicTable.size() == Table.size());
#else
  REQUIRE(BaseHandler->GetDirectPassthroughTable().empty());
#endif

  // Hot direct-passthrough syscalls must map to exact ARM64 Linux kernel syscall numbers.
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_write] == FEX::HLE::Arm64::SYSCALL_Arm64_write);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex] == FEX::HLE::Arm64::SYSCALL_Arm64_futex);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_sched_yield] == FEX::HLE::Arm64::SYSCALL_Arm64_sched_yield);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_recvmsg] == FEX::HLE::Arm64::SYSCALL_Arm64_recvmsg);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_sendmsg] == FEX::HLE::Arm64::SYSCALL_Arm64_sendmsg);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clock_gettime] == FEX::HLE::Arm64::SYSCALL_Arm64_clock_gettime);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pread_64] == FEX::HLE::Arm64::SYSCALL_Arm64_pread_64);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pwrite_64] == FEX::HLE::Arm64::SYSCALL_Arm64_pwrite_64);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_enter] == FEX::HLE::Arm64::SYSCALL_Arm64_io_uring_enter);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_register] == FEX::HLE::Arm64::SYSCALL_Arm64_io_uring_register);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_bpf] == FEX::HLE::Arm64::SYSCALL_Arm64_bpf);
  CHECK(X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_bpf)->NumArgs == 5);

  // Runtime kernel-version-gated syscalls inherit host kernel checks automatically.
  if (BaseHandler->IsHostKernelVersionAtLeast(5, 16, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_waitv] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_waitv);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_waitv] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 5, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_cachestat] == FEX::HLE::Arm64::SYSCALL_Arm64_cachestat);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_cachestat] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 6, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_fchmodat2] == FEX::HLE::Arm64::SYSCALL_Arm64_fchmodat2);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_fchmodat2] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 8, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wake] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_wake);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wait] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_wait);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_requeue] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_requeue);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wake] == -1);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wait] == -1);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_requeue] == -1);
  }

  // ioctl uses the -2 sentinel for inline UFFDIO filtering before ARM64 ioctl.
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ioctl] == FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ioctl] == -2);

  // Signal-sending syscalls are conservatively kept on the slow path (-1).
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_kill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_tkill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_tgkill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigqueueinfo] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_tgsigqueueinfo] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pidfd_send_signal] == -1);

  // These can wait with a signal mask of their own, which SignalDelegator has to know.
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ppoll] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pselect6] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_epoll_pwait] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_epoll_pwait2] == -1);

  // Non-passthrough / emulated syscalls MUST stay on the slow path (-1).
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_setpgid] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_setup] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_perf_event_open] == -1);
  CHECK(X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_perf_event_open)->NumArgs == 5);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_openat] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_close] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_mmap] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_munmap] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_mprotect] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_brk] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clone] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clone3] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_execve] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_exit] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_exit_group] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigaction] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigprocmask] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigreturn] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_seccomp] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_prctl] == -1);

  // x86-64 syscall gap [335, 424) MUST stay -1.
  for (int Nr = 335; Nr < 424; ++Nr) {
    CHECK(Table[Nr] == -1);
  }

  // Validate all entries are in-range and count populated fast-path slots.
  size_t DirectCount = 0;
  size_t IoctlCount = 0;
  for (int16_t Entry : Table) {
    if (Entry >= 0) {
      CHECK(Entry < FEX::HLE::Arm64::SYSCALL_Arm64_MAX);
      ++DirectCount;
    } else if (Entry == FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL) {
      ++IoctlCount;
    } else {
      CHECK(Entry == -1);
    }
  }
  CHECK(IoctlCount == 1);
  CHECK(DirectCount >= 160);

  // Verify RegisterSyscall_64 records explicit passthrough numbers and defaults non-passthroughs to -1.
  constexpr int UnusedPassthroughSlot = 500;
  constexpr int UnusedSlowSlot = 501;
  REQUIRE(Table[UnusedPassthroughSlot] == -1);
  REQUIRE(Table[UnusedSlowSlot] == -1);
  FEX::HLE::x64::RegisterSyscall(BaseHandler.get(), UnusedPassthroughSlot, "dummy_fast", DummySyscall, int16_t {42});
  FEX::HLE::x64::RegisterSyscall(BaseHandler.get(), UnusedSlowSlot, "dummy_slow", DummySyscall);
  CHECK(Table[UnusedPassthroughSlot] == 42);
  CHECK(Table[UnusedSlowSlot] == -1);

  // Verify Dispatcher initialization succeeds with this handler attached.
  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(BaseHandler.get());
  REQUIRE(Env.CTX->InitCore());
}

TEST_CASE("DirectSyscallPassthroughTable_DisableIOUring") {
  TestEnv Env(true, true);

  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto Table = X64Handler->GetX64DirectPassthroughTable();
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_setup] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_enter] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_register] == -1);
}

TEST_CASE("DirectSyscallPassthroughTable_32BitDisabled") {
  TestEnv Env(false, false);

  auto Allocator = FEX::HLE::CreatePassthroughAllocator();
  auto BaseHandler = FEX::HLE::x32::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr, std::move(Allocator));
  REQUIRE(BaseHandler != nullptr);
  CHECK(BaseHandler->GetDirectPassthroughTable().empty());
}

TEST_CASE("SyscallUserDispatch_PrctlValidation") {
  constexpr uint64_t PrSetSyscallUserDispatch = 59;
  constexpr uint64_t DispatchOff = 0;
  constexpr uint64_t DispatchExclusiveOn = 1;
  constexpr uint64_t DispatchInclusiveOn = 2;

  TestEnv Env(true, false);
  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
  REQUIRE(PrctlDef != nullptr);
  REQUIRE(PrctlDef->NumArgs == 5);

  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(BaseHandler.get());
  REQUIRE(Env.CTX->InitCore());

  auto* InternalThread = Env.CTX->CreateThread();
  REQUIRE(InternalThread != nullptr);
  FEX::HLE::ThreadStateObject ThreadObj {};
  InternalThread->FrontendPtr = &ThreadObj;
  auto* Frame = InternalThread->CurrentFrame;

  auto CallSUD = [&](uint64_t Mode, uint64_t Offset, uint64_t Length, uint64_t Selector) -> int64_t {
    return static_cast<int64_t>(PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, Mode, Offset, Length, Selector));
  };

  auto CheckState = [&](uint8_t Mode, uint64_t Offset, uint64_t Length, const uint8_t* Selector) {
    CHECK(ThreadObj.SyscallUserDispatch.Mode == Mode);
    CHECK(ThreadObj.SyscallUserDispatch.Offset == Offset);
    CHECK(ThreadObj.SyscallUserDispatch.Length == Length);
    CHECK(ThreadObj.SyscallUserDispatch.Selector == Selector);
    CHECK(Frame->SUDMode == Mode);
    CHECK(Frame->SUDOffset == Offset);
    CHECK(Frame->SUDLength == Length);
  };

  uint8_t SelectorByte = 0;
  const uint64_t SelectorAddr = reinterpret_cast<uint64_t>(&SelectorByte);

  // Inclusive mode unconditionally rejects zero length, including (0, 0, nullptr).
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, ~0ULL - 0xFFF, 0x1000, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, ~0ULL - 0xFF, 0x200, SelectorAddr) == -EINVAL);
  CheckState(0, 0, 0, nullptr);

  // Exclusive mode accepts (0, 0) with or without selector, and rejects non-zero offset with 0 length or overflow.
  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, 0) == 0);
  CheckState(DispatchExclusiveOn, 0, 0, nullptr);

  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, SelectorAddr) == 0);
  CheckState(DispatchExclusiveOn, 0, 0, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0x400000, 0x2000, SelectorAddr) == 0);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  // Failed prctl calls (EINVAL / EFAULT) must leave the prior active dispatch state unchanged.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchInclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, ~0ULL - 0xFF, 0x200, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchOff, 1, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(3, 0, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, FEX::HLE::SyscallHandler::TASK_MAX_64BIT) == -EFAULT);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  // Valid inclusive mode ranges succeed and update state.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0x1000, SelectorAddr) == 0);
  CheckState(DispatchInclusiveOn, 0, 0x1000, &SelectorByte);

  CHECK(CallSUD(DispatchInclusiveOn, 0x500000, 0x3000, SelectorAddr) == 0);
  CheckState(DispatchInclusiveOn, 0x500000, 0x3000, &SelectorByte);

  // Failed inclusive/exclusive call while inclusive is active also leaves prior inclusive state unchanged.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CheckState(DispatchInclusiveOn, 0x500000, 0x3000, &SelectorByte);

  // Disabling clears both ThreadStateObject and CpuStateFrame SUD fields.
  CHECK(CallSUD(DispatchOff, 0, 0, 0) == 0);
  CheckState(0, 0, 0, nullptr);

  InternalThread->FrontendPtr = nullptr;
  Env.CTX->DestroyThread(InternalThread);
}

TEST_CASE("SyscallUserDispatch_FatalTerminalSignals") {
  constexpr uint64_t PrSetSyscallUserDispatch = 59;
  constexpr uint64_t DispatchExclusiveOn = 1;

  auto* SharedFlags = static_cast<volatile uint32_t*>(
    ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SharedFlags != MAP_FAILED);

  auto RunChildCase = [&](int ExpectedSignal, uint8_t SelectorVal, bool UnreadableSelector) {
    SharedFlags[0] = 0; // Set if host/guest handler ran
    SharedFlags[1] = 0; // Set if HandleSyscall returned

    const pid_t Child = ::fork();
    REQUIRE(Child >= 0);
    if (Child == 0) {
      TestEnv Env(true, false);
      auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
      if (!BaseHandler) {
        ::_exit(90);
      }
      auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
      const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
      Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
      Env.CTX->SetSyscallHandler(BaseHandler.get());
      if (!Env.CTX->InitCore()) {
        ::_exit(91);
      }

      auto* InternalThread = Env.CTX->CreateThread();
      if (!InternalThread) {
        ::_exit(92);
      }
      FEX::HLE::ThreadStateObject ThreadObj {};
      ThreadObj.Thread = InternalThread;
      InternalThread->FrontendPtr = &ThreadObj;
      Env.SignalDelegation->RegisterTLSState(&ThreadObj);
      auto* Frame = InternalThread->CurrentFrame;

      // Install a guest handler (and host callback) for ExpectedSignal to verify ForceExitSignal bypasses it.
      FEX::HLE::GuestSigAction GuestSA {};
      GuestSA.sigaction_handler.handler = reinterpret_cast<void (*)(int)>(0x10000);
      GuestSA.sa_flags = SA_SIGINFO;
      Env.SignalDelegation->RegisterGuestSignalHandler(ExpectedSignal, &GuestSA, nullptr);
      Env.SignalDelegation->RegisterHostSignalHandlerForGuest(
        ExpectedSignal, [&](FEXCore::Core::InternalThreadState*, int, void*, void*, FEX::HLE::GuestSigAction*, stack_t*) -> bool {
          SharedFlags[0] = 1;
          return true;
        });

      // For SIGSYS, also block it in the host mask to verify ForceExitSignal unblocks it.
      // Keep SIGSEGV unblocked so CopyFromUser faults into HandleFrontendSIGSEGV -> EFAULT -> ForceExitSignal.
      if (!UnreadableSelector) {
        sigset_t BlockSet {};
        sigemptyset(&BlockSet);
        sigaddset(&BlockSet, ExpectedSignal);
        ::sigprocmask(SIG_BLOCK, &BlockSet, nullptr);
      }

      uint8_t SelectorByte = SelectorVal;
      uint64_t SelectorAddr = reinterpret_cast<uint64_t>(&SelectorByte);
      if (UnreadableSelector) {
        void* GuardPage = ::mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (GuardPage == MAP_FAILED) {
          ::_exit(93);
        }
        SelectorAddr = reinterpret_cast<uint64_t>(GuardPage);
      }

      if (PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, DispatchExclusiveOn, 0, 0, SelectorAddr) != 0) {
        ::_exit(94);
      }

      Frame->State.rip = 0x200000;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = FEX::HLE::x64::SYSCALL_x64_getpid;
      BaseHandler->HandleSyscall(Frame);
      SharedFlags[1] = 1;
      ::_exit(95);
    }

    int Status = 0;
    REQUIRE(::waitpid(Child, &Status, 0) == Child);
    REQUIRE(WIFSIGNALED(Status));
    CHECK(WTERMSIG(Status) == ExpectedSignal);
    CHECK(SharedFlags[0] == 0);
    CHECK(SharedFlags[1] == 0);
  };

  SECTION("Invalid selector byte 2 terminates with uncatchable SIGSYS") {
    RunChildCase(SIGSYS, 2, false);
  }

  SECTION("Invalid selector byte 0xff terminates with uncatchable SIGSYS") {
    RunChildCase(SIGSYS, 0xff, false);
  }

#ifdef ARCHITECTURE_arm64
  SECTION("Unreadable PROT_NONE selector terminates with uncatchable SIGSEGV") {
    RunChildCase(SIGSEGV, 0, true);
  }
#endif

  SECTION("Normal BLOCK (1) and nullptr selector deliver catchable SYS_USER_DISPATCH SIGSYS") {
    auto RunCatchableCase = [&](bool UseNullSelector) {
      SharedFlags[0] = 0; // Handler ran
      SharedFlags[1] = 0; // si_code
      SharedFlags[2] = 0; // si_syscall
      SharedFlags[3] = 0; // si_arch

      const pid_t Child = ::fork();
      REQUIRE(Child >= 0);
      if (Child == 0) {
        TestEnv Env(true, false);
        auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
        if (!BaseHandler) {
          ::_exit(90);
        }
        auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
        const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
        Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
        Env.CTX->SetSyscallHandler(BaseHandler.get());
        if (!Env.CTX->InitCore()) {
          ::_exit(91);
        }

        auto* InternalThread = Env.CTX->CreateThread();
        if (!InternalThread) {
          ::_exit(92);
        }
        FEX::HLE::ThreadStateObject ThreadObj {};
        ThreadObj.Thread = InternalThread;
        InternalThread->FrontendPtr = &ThreadObj;
        Env.SignalDelegation->RegisterTLSState(&ThreadObj);
        auto* Frame = InternalThread->CurrentFrame;

        FEX::HLE::GuestSigAction GuestSA {};
        GuestSA.sigaction_handler.handler = reinterpret_cast<void (*)(int)>(0x10000);
        GuestSA.sa_flags = SA_SIGINFO;
        Env.SignalDelegation->RegisterGuestSignalHandler(SIGSYS, &GuestSA, nullptr);
        Env.SignalDelegation->RegisterHostSignalHandlerForGuest(
          SIGSYS, [&](FEXCore::Core::InternalThreadState*, int, void* InfoPtr, void*, FEX::HLE::GuestSigAction*, stack_t*) -> bool {
            const auto* Info = static_cast<const siginfo_t*>(InfoPtr);
            SharedFlags[0] = 1;
            SharedFlags[1] = static_cast<uint32_t>(Info->si_code);
            SharedFlags[2] = static_cast<uint32_t>(Info->si_syscall);
            SharedFlags[3] = static_cast<uint32_t>(Info->si_arch);
            return true;
          });

        uint8_t SelectorByte = 1; // SYSCALL_DISPATCH_FILTER_BLOCK
        const uint64_t SelectorAddr = UseNullSelector ? 0 : reinterpret_cast<uint64_t>(&SelectorByte);
        if (PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, DispatchExclusiveOn, 0, 0, SelectorAddr) != 0) {
          ::_exit(94);
        }

        Frame->State.rip = 0x200000;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = FEX::HLE::x64::SYSCALL_x64_getpid;
        BaseHandler->HandleSyscall(Frame);
        ::_exit(Frame->State.rip == 0x200002 ? 0 : 96);
      }

      int Status = 0;
      REQUIRE(::waitpid(Child, &Status, 0) == Child);
      REQUIRE(WIFEXITED(Status));
      CHECK(WEXITSTATUS(Status) == 0);
      CHECK(SharedFlags[0] == 1);
      CHECK(SharedFlags[1] == 2); // SYS_USER_DISPATCH
      CHECK(SharedFlags[2] == FEX::HLE::x64::SYSCALL_x64_getpid);
      CHECK(SharedFlags[3] == AUDIT_ARCH_X86_64);
    };

    RunCatchableCase(false);
    RunCatchableCase(true);
  }

  ::munmap(const_cast<uint32_t*>(SharedFlags), 4096);
}
