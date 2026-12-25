// SPDX-License-Identifier: MIT
// Dropping code leaves out a call-return stack that is still empty, CPUState::callret_use tells that. rt_sigreturn puts the state of a
// thread back to what it was before the signal, but not the stack. So it must not bring back that the stack is empty.
#include "ArchHelpers/MContext.h"
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <mutex>
#include <ucontext.h>
#include <utility>
#include <vector>

// The signals here are made up, with the context that an Arm64 kernel would give.
#ifdef ARCHITECTURE_arm64
namespace {
using FEXCore::Core::CPUState;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct TestEnv {
  fextl::unique_ptr<FEX::LinuxEmulation::Threads::StackTracker> StackTracker;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;

  TestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");

    StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();
    auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
  }

  ~TestEnv() {
    SignalDelegation.reset();
    CTX.reset();
    FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
    FEXCore::Config::Shutdown();
  }
};
} // namespace

TEST_CASE("CallRetStackSignal - a stack that a signal handler has used isn't empty") {
  namespace HostContext = FEX::ArchHelpers::Context;
  constexpr uint64_t WaitRIP = 0x10'0000, HandlerRIP = 0x20'0000, RestorerRIP = 0x21'0000;
  // Linux needs a restorer to start a handler of a 64-bit program.
  constexpr uint64_t X86_SA_RESTORER = 0x04000000;

  TestEnv Env;
  auto Handler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(Handler);
  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(Handler.get());
  REQUIRE(Env.CTX->InitCore());

  auto& TM = Handler->TM;
  auto ThreadObject = TM.CreateThread();
  TM.TrackThread(ThreadObject);
  Env.SignalDelegation->RegisterTLSState(ThreadObject);
  auto Thread = ThreadObject->Thread;
  auto& State = Thread->CurrentFrame->State;

  // What another thread does with this one when it drops code. It only counts the drop when it is done with all threads.
  const auto Drop = [&] {
    std::lock_guard lk(Env.CTX->GetCodeInvalidationMutex());
    Env.CTX->InvalidateThreadCachedCodeRange(Thread, 0x30'0000, 4096, true);
  };

  const auto SendSignal = [&](int Signal, int Code, ucontext_t* Context) {
    siginfo_t Info {};
    Info.si_signo = Signal;
    Info.si_code = Code;
    Env.SignalDelegation->HandleSignal(ThreadObject, Signal, &Info, Context);
  };

  FEX::HLE::GuestSigAction Action {};
  Action.sigaction_handler.sigaction = reinterpret_cast<void (*)(int, siginfo_t*, void*)>(HandlerRIP);
  Action.sa_flags = SA_SIGINFO | X86_SA_RESTORER;
  Action.restorer = reinterpret_cast<void (*)()>(RestorerRIP);
  REQUIRE(Env.SignalDelegation->RegisterGuestSignalHandler(SIGUSR1, &Action, nullptr) == 0);

  // The thread waits in a syscall, with all registers in its state.
  std::vector<uint8_t> GuestStack(64 * 1024), HostStack(64 * 1024);
  State.rip = WaitRIP;
  State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(GuestStack.data() + GuestStack.size());
  Thread->CurrentFrame->InSyscallInfo = 0xFFFF;
  ucontext_t Context {};
  auto FPRState = reinterpret_cast<HostContext::HostFPRState*>(&Context.uc_mcontext.__reserved[0]);
  FPRState->Head.Magic = HostContext::FPR_MAGIC;
  FPRState->Head.Size = sizeof(HostContext::HostFPRState);
  HostContext::SetSp(&Context, reinterpret_cast<uint64_t>(HostStack.data() + HostStack.size()));

  Drop();
  REQUIRE(State.callret_use == (CPUState::CALLRET_OUTSIDE | CPUState::CALLRET_EMPTY));

  // The signal arrives before the drop is counted. If it was counted, rt_sigreturn would empty the stack.
  SendSignal(SIGUSR1, SI_USER, &Context);
  REQUIRE(State.rip == HandlerRIP);
  REQUIRE(*reinterpret_cast<const uint64_t*>(State.gregs[FEXCore::X86State::REG_RSP]) == RestorerRIP);

  // The handler has made calls. If it returned more often than that before, this is also where the interrupted code returns to.
  std::atomic_ref Entry(*reinterpret_cast<uint64_t*>(State.callret_sp));
  Entry.store(1, std::memory_order_relaxed);
  State.callret_use = CPUState::CALLRET_LEFT;

  // It returns to the restorer, and that calls rt_sigreturn.
  State.gregs[FEXCore::X86State::REG_RSP] += 8;
  HostContext::SetPc(&Context, Env.SignalDelegation->GetConfig().SignalHandlerReturnAddressRT);
  SendSignal(SIGILL, ILL_ILLOPC, &Context);
  REQUIRE(State.rip == WaitRIP);
  REQUIRE(Entry.load(std::memory_order_relaxed) == 1);

  // Now it waits again, and the next drop has to empty the stack.
  CHECK(State.callret_use == CPUState::CALLRET_IN_USE);
  Drop();
  CHECK(Entry.load(std::memory_order_relaxed) == 0);

  Thread->CurrentFrame->InSyscallInfo = 0;
  Env.SignalDelegation->UninstallTLSState(ThreadObject);
  TM.DestroyThread(ThreadObject);
}
#else
// Without a test case here, the program has nothing to list, and ctest then runs no test at all.
TEST_CASE("CallRetStackSignal") {
  SKIP("Needs an Arm64 host");
}
#endif
